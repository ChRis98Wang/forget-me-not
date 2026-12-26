"""CPU tests for batched FMN state, PPO replay and portable actor weights."""

import tempfile
import unittest
from pathlib import Path

import torch

from q1_core import ACTOR_SHAPES, Camera

from .lab31 import Agent, BatchedPolicy
from .policy import ForgetMeNotPolicy, PolicyConfig


def packet(policy, batch, ages, visible, generator):
    obs = {key: torch.randn((batch, *(shape or (8, 10))), generator=generator) * 0.2
           for key, shape in ACTOR_SHAPES.items()}
    obs["q"] += policy.nominal
    obs["depth"] = (1 + obs["depth"]) * torch.tensor(visible)[:, None, None]
    obs["valid"] = torch.tensor(visible, dtype=torch.float32)[:, None]
    obs["age"] = torch.tensor(ages, dtype=torch.float32)[:, None]
    return obs


class BatchedMemoryTests(unittest.TestCase):
    @torch.no_grad()
    def test_independent_clocks_and_partial_reset_match_scalar_weights(self):
        generator = torch.Generator().manual_seed(13)
        config = PolicyConfig.profile("smoke")
        batched = BatchedPolicy(config)
        for layer in batched.memory.blocks:
            for parameter in (layer.age_map, layer.pose_map, layer.pose_read):
                parameter.normal_(std=0.04, generator=generator)
        scalar = ForgetMeNotPolicy(config)
        scalar.load_state_dict(batched.state_dict())
        batched_state, scalar_states = None, [None, None, None]
        did_promote = did_blind_read = did_delay = False
        for step in range(37):
            relative = step if step < 12 else step - 12 if step < 22 else step - 22
            elapsed = [step, step, relative]
            resets = torch.tensor([step == 0, step == 0, step in (0, 12, 22)])
            fresh = ["regular", "delayed", "regular"]
            ages = [((tick % 5) if mode == "regular" else tick - (((tick - 3) // 7) * 7 + 0.5)) * 0.02
                    for tick, mode in zip(elapsed, fresh)]
            visible = [step < 20, 3 <= step < 26, relative >= 2]
            obs = packet(batched, 3, ages, visible, generator)
            output = batched(obs, batched_state, reset=resets)
            batched_state = output.state
            for row in range(3):
                reference = scalar({key: value[row].numpy() for key, value in obs.items()},
                                   None if resets[row] else scalar_states[row])
                scalar_states[row] = reference.state
                self.assertEqual(bool(output.decision.queried[row]), reference.decision.queried)
                self.assertEqual(bool(output.decision.captured[row]), reference.decision.captured)
                self.assertEqual(int(output.decision.destination[row]), reference.decision.destination)
                torch.testing.assert_close(output.mean[row], reference.mean, rtol=2e-5, atol=2e-7)
                torch.testing.assert_close(output.odometer_increment[row], reference.odometer_increment,
                                           rtol=2e-5, atol=2e-7)
                memory = batched_state.memory
                original = reference.state.memory
                torch.testing.assert_close(memory.stack[row].transpose(0, 1), original.stack, atol=6e-7, rtol=2e-5)
                torch.testing.assert_close(memory.valid[row], original.valid)
                torch.testing.assert_close(memory.stamp[row].float(), original.stamp)
                torch.testing.assert_close(memory.pose[row], original.pose, atol=2e-7, rtol=2e-5)
                torch.testing.assert_close(memory.score[row], original.score, atol=2e-7, rtol=2e-5)
                torch.testing.assert_close(memory.attention[row], original.attention, atol=2e-7, rtol=2e-5)
            did_promote |= bool((output.decision.destination >= 0).any())
            did_blind_read |= step >= 20 and bool(batched_state.memory.attention[0, :, :config.long].sum() > 0)
            if output.decision.captured[1]:
                did_delay |= bool(batched_state.memory.last_capture[1] < batched_state.memory.last_query[1])
        self.assertTrue(did_promote and did_blind_read and did_delay)

    @torch.no_grad()
    def test_default_capacity_and_long_term_protection(self):
        torch.manual_seed(17)
        generator = torch.Generator().manual_seed(17)
        actor = BatchedPolicy(PolicyConfig())
        self.assertEqual((40, 160), (actor.config.recent, actor.config.long))
        state = actor.zero_state(2)
        for _ in range(actor.memory.size):
            output = actor(packet(actor, 2, [0.0, 0.0], [True, False], generator), state)
            state = output.state
        self.assertEqual([200, 0], state.memory.valid.sum(dim=-1).tolist())
        self.assertGreaterEqual(float(state.memory.attention[0, :, :actor.config.long].sum()), 0.01)
        protected = BatchedPolicy(PolicyConfig.profile("smoke"))
        protected.memory.age_floor = 7.0
        stamp = torch.tensor([[0, 4, 6, 8, 9, 10]], dtype=torch.float32).repeat(3, 1)
        score = torch.tensor([[0.1, 0.9, 0.2, 0.3, 0.4, 0.5],
                              [0.1, 0.9, 0.2, 0.3, 0.05, 0.5],
                              [0.1, 0.9, 0.2, 0.3, 0.05, 0.5]])
        valid = torch.ones_like(stamp, dtype=torch.bool)
        valid[2, 1] = False
        slots = protected._destination(valid, stamp, score, 10.0 - stamp)
        self.assertEqual([2, -1, 1], slots.tolist())

    @torch.no_grad()
    def test_mirrored_odometry_uses_only_proprioception(self):
        generator = torch.Generator().manual_seed(3)
        actor = BatchedPolicy(PolicyConfig.profile("smoke"))
        mirror = actor.odometer
        state = actor.zero_state(2)
        for _ in range(4):
            obs = packet(actor, 2, [0.0, 0.0], [True, False], generator)
            for key, origin in (("q", actor.nominal), ("dq", 0.0), ("action", 0.0)):
                obs[key][1] = origin + (obs[key][0] - origin)[mirror.permutation] * mirror.joint_signs
            obs["imu"][1] = obs["imu"][0] * mirror.imu_signs
            obs["gait"][1] = torch.cat((-obs["gait"][0, :2], obs["gait"][0, 2:]))
            output = actor(obs, state)
            state = output.state
            torch.testing.assert_close(output.odometer_increment[1], output.odometer_increment[0] * mirror.step_signs)
            torch.testing.assert_close(state.odo_hidden[1], state.odo_hidden[0].flip(dims=(0,)))
            self.assertFalse(torch.equal(output.mean[0], output.mean[1]))
        self.assertGreater(float(output.odometer_increment.norm()), 0.0)


class AgentTests(unittest.TestCase):
    def test_ppo_replay_timeout_checkpoint_and_actor_only_inference(self):
        torch.manual_seed(17)
        generator = torch.Generator().manual_seed(17)
        camera = Camera(width=10, height=8)
        agent = Agent("", camera, 3, "cpu", epochs=2)
        agent.REPLAY_BATCH_ENVS = 2

        def observation(ages, visible):
            return {"policy": packet(agent.policy, 3, ages, visible, generator),
                    "critic": {key: torch.randn((3, size), generator=generator) * 0.1
                               for key, size in (("critic", 12), ("delta", 3), ("fmn", 45))}}

        initial_actor = {key: value.clone() for key, value in agent.policy.state_dict().items()}
        for step in range(8):
            obs = observation([0.02 * (step % 5), 0.0, 0.0], [step < 5, step < 2, True])
            reset = torch.tensor([step == 0, step in (0, 5), step in (0, 5)])
            final = observation([0, 0, 0], [True] * 3) if step == 4 else None
            next_obs = observation([0, 0, 0], [True] * 3)
            action = agent.act(obs, reset, training=True)
            self.assertEqual((3, 22), action.shape)
            self.assertFalse(action.requires_grad)
            term = torch.tensor([False, step == 4, False])
            timeout = torch.tensor([False, False, step == 4])
            rewards = torch.ones(3, 2)
            agent.record(rewards, term, timeout, final, next_obs)
            if step == 4:
                with torch.no_grad():
                    expected = agent.heads.value(agent._value_input(final))[2, 0]
                torch.testing.assert_close(agent._rollout[-1].next_value[2], expected)
                self.assertEqual(0.0, float(agent._rollout[-1].next_value[1]))
                torch.testing.assert_close(agent._rollout[-1].reward, rewards.sum(dim=1))
        state_before = agent._state
        metrics = agent.update()
        self.assertGreater(metrics["gradient_norm"], 0.0)
        self.assertLess(metrics["rollout_replay_log_prob_error"], 1e-4)
        self.assertIs(agent._state, state_before)
        self.assertFalse(agent._rollout)
        self.assertFalse(torch.equal(initial_actor["actor_head.4.weight"], agent.policy.actor_head[4].weight))
        self.assertFalse(torch.equal(initial_actor["odometer.cell.weight_hh"], agent.policy.odometer.cell.weight_hh))
        self.assertFalse(torch.equal(initial_actor["memory.blocks.0.pose_map"], agent.policy.memory.blocks[0].pose_map))

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fmn.pt"
            torch.save(agent.state_dict(), path)
            restored = Agent("", camera, 3, "cpu", epochs=2)
            restored.load_state_dict(torch.load(path, weights_only=True))
            old_steps = [sample["step"].item() for sample in agent.optimizer.state.values()]
            self.assertEqual(old_steps, [sample["step"].item() for sample in restored.optimizer.state.values()])
            self.assertIn(2, old_steps)
            all_reset = torch.ones(3, dtype=torch.bool)
            obs = observation([0, 0, 0], [True] * 3)
            actor_only = {"policy": obs["policy"]}
            torch.testing.assert_close(restored.act(actor_only, all_reset, training=False),
                                       agent.act(obs, all_reset, training=False), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
