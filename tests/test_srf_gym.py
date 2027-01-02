""".venv/bin/python -m unittest discover -s tests"""
import hashlib
import json
import re
import shutil
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import mujoco
import torch
import yaml
from srf_gym.control import VelocityProfile, approach
from srf_gym.agents.base_agent import ActorCfg, BaseAgentCfg, CriticCfg, PPOCfg
from srf_gym.board import Board, handler
from srf_gym.configclass import configclass, missing, override, to_yaml, update
from srf_gym.envs.base_env import BaseEnv
from srf_gym.envs.base_env_cfg import BaseEnvCfg, SceneCfg
from srf_gym.common_terms import action_change, alive, joint_position, joint_velocity, previous_action
from srf_gym.export import PolicyFolder, export
from srf_gym.registry import Task
from srf_gym.pictures import Pictures, Videos
from srf_gym import lang
from srf_gym.report import COMMON, Measure, Report, shots
from srf_gym.sensors import DepthCamera
from srf_gym.terms import ActionTerm, EventTerm, ObservationGroup, ObservationTerm, RewardTerm, TerminationTerm
from srf_gym.train import Trainer, load_policy
from srf_gym.world import CpuWorld, WarpWorld, model_sha256

# x 로만 가는 수레와 벽 (x = 1). 수레 앞면은 +0.1
CART = """<mujoco><option timestep="0.01"/><worldbody>
<geom name="wall" type="box" size="0.05 1 0.5" pos="1.05 0 0"/>
<body name="cart"><joint name="x" type="slide" axis="1 0 0" damping="1"/><geom name="cart" type="box" size="0.1 0.1 0.1" mass="1" group="1"/></body>
</worldbody><actuator><velocity name="x" joint="x" kv="50"/></actuator></mujoco>"""


@configclass
class CartEnvCfg(BaseEnvCfg):
    policy_task = "cart"
    sim_dt = 0.01
    decimation = 10
    ticks = 2
    episode_length_s = 2.0
    scene = SceneCfg(num_envs=4, contacts=8, constraints=32)
    eval_num_envs = 4
    sample_every = 1
    robot = None


@configclass
class CartAgentCfg(BaseAgentCfg):
    num_steps_per_env = 8
    max_iterations = 3
    save_interval = 2
    obs_groups = {"actor": ["policy"], "critic": ["policy"]}
    actor = ActorCfg(hidden_dims=[16], obs_normalization=True, distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"})
    critic = CriticCfg(hidden_dims=[16], obs_normalization=True)
    algorithm = PPOCfg(num_learning_epochs=2, num_mini_batches=2, learning_rate=1e-3, entropy_coef=0.0)


class CartEnv(BaseEnv):
    """목표 자리에 닿으면 끝. 벽에 닿아도 끝."""

    def __init__(self, world, seed=1):
        super().__init__(CartEnvCfg(seed=seed), world)
        self.goal = torch.zeros(self.num_envs, 1, device=self.device)
        self.cart, self.wall = (torch.tensor([world.model.geom(g).name == name for g in range(world.model.ngeom)], device=self.device) for name in ("cart", "wall"))
        self.set_terms(
            actions=[ActionTerm("velocity", "m/s", -0.5, 1.5)],
            observations={"policy": [ObservationTerm("x", 1, "m", lambda e: e.world.qpos), ObservationTerm("goal", 1, "m", lambda e: e.goal)]},
            rewards=[RewardTerm("distance", -1.0, lambda e: (e.world.qpos - e.goal).abs()[:, 0])],
            terminations=[TerminationTerm("wall", lambda e: e.world.touching(e.cart, e.wall)), TerminationTerm("time_out", lambda e: e.steps >= e.max_steps, truncated=True)],
            events=[EventTerm("start", CartEnv.start)],
        )

    def start(self, mask):
        self.goal[mask] = self.uniform(0.0, 0.8, 1)[mask]
        self.world.set_state(mask, self.uniform(-0.5, 0.0, 1), torch.zeros_like(self.world.qvel))

    def apply_action(self, tick):
        self.world.ctrl[:] = self.action


def cart_world(num_envs=4, warp=False):
    model = mujoco.MjModel.from_xml_string(CART)
    return WarpWorld(model, num_envs, 8, 32, ("actuator_gainprm",)) if warp else CpuWorld(model, num_envs, ("actuator_gainprm",))


class CfgTest(unittest.TestCase):
    def test_what_the_task_must_set_is_asked_for_by_name(self):
        @configclass
        class Half(BaseAgentCfg):
            num_steps_per_env = 8
        with self.assertRaisesRegex(TypeError, r"max_iterations.*actor\.hidden_dims.*algorithm\.learning_rate"):
            Half()
        with self.assertRaisesRegex(TypeError, "size"):
            configclass(type("NoValue", (), {"__annotations__": {"size": int}}))

    def test_every_cfg_has_its_own_values(self):
        one, two = CartAgentCfg(), CartAgentCfg()
        one.actor.hidden_dims.append(4)
        one.algorithm.gamma = 0.5
        self.assertEqual((two.actor.hidden_dims, two.algorithm.gamma), ([16], 0.99))

    def test_override_and_read_back(self):
        cfg = CartEnvCfg()
        override({"env": cfg}, ["env.scene.num_envs=16", "env.episode_length_s=3"])
        again = CartEnvCfg()
        update(again, yaml.safe_load(to_yaml(cfg)))
        self.assertEqual((again, again.scene.num_envs, again.episode_length_s), (cfg, 16, 3))
        self.assertEqual(missing(cfg, {**yaml.safe_load(to_yaml(cfg)), "scene": {"num_envs": 1}}), ["scene.path", "scene.contacts", "scene.constraints"])
        for wrong, error in (("env.scene.num_env=1", KeyError), ("env.scen.num_envs=1", KeyError), ("env.seed=one", TypeError), ("agent.seed=1", ValueError), ("env.seed", ValueError)):
            with self.assertRaises(error):
                override({"env": cfg}, [wrong])


class ControlTest(unittest.TestCase):
    def test_approach_is_limited(self):
        self.assertTrue(torch.allclose(approach(torch.tensor([0.0, 0.0, 1.0]), torch.tensor([1.0, 0.05, -1.0]), 0.1), torch.tensor([0.1, 0.05, 0.9])))

    def test_profile_stops_on_target_within_limits(self):
        profile, dt, last = VelocityProfile(torch.zeros(1, 2), 1.5, 7.5), 0.01, torch.zeros(1, 2)
        target = torch.tensor([[1.0, -0.01]])
        for _ in range(200):
            now = profile.step(target, dt).clone()
            self.assertLessEqual(float((now - last).abs().max()), 1.5 * dt + 1e-6)
            self.assertLessEqual(float(now[0, 0]), 1.0)
            last = now
        self.assertTrue(torch.equal(last, target))


class EnvTest(unittest.TestCase):
    def test_what_a_task_writes_reaches_the_physics(self):
        world = cart_world(2)
        world.qpos[1], world.qvel[1] = -0.5, 1.0
        world.step(1)
        self.assertEqual(float(world.qvel[0]), 0.0)
        self.assertGreater(float(world.qvel[1]), 0.2)
        self.assertGreater(float(world.qpos[1]), -0.5)

    def roll(self, seed):
        env, raw = CartEnv(cart_world(), seed), torch.Generator().manual_seed(5)
        out = [env.reset()["policy"]]
        for _ in range(60):
            obs, reward, *_ = env.step(torch.randn(4, 1, generator=raw))
            out += [obs["policy"].clone(), reward]
        return out

    def test_same_seed_same_result(self):
        first, again, other = self.roll(1), self.roll(1), self.roll(2)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(first, again)))
        self.assertFalse(torch.equal(first[0], other[0]))

    def test_ends_and_first_observation(self):
        env = CartEnv(cart_world())
        env.reset()
        hit_wall = timed_out = False
        for step in range(1, 41):
            raw = torch.tensor([[1.0], [-1.0], [-1.0], [1.0]])
            obs, _, terminated, truncated, log = env.step(raw)
            self.assertFalse((terminated & truncated).any())
            self.assertTrue(torch.equal(truncated, torch.tensor([False, True, True, False])) if step % 20 == 0 else not truncated[1:3].any())
            hit_wall |= bool(terminated[0])
            timed_out |= bool(truncated[1])
            done = terminated | truncated
            self.assertTrue((obs["policy"][done, 0] <= 0.0).all())  # 새 판의 자리 (−0.5 … 0) 를 본다
            self.assertTrue((env.steps[done] == 0).all())
            if terminated[0]:
                self.assertGreater(float(log["end/wall"]), 0)
                self.assertEqual([float(log[f"action/{name}"]) for name in ("size", "edge")], [1.0, 1.0])
        self.assertTrue(hit_wall and timed_out)

    def test_common_terms(self):
        env = CartEnv(cart_world())
        env.reset()
        env.step(torch.full((4, 1), -1.0))  # −0.5 m/s
        self.assertEqual(action_change(env).tolist(), [0.25] * 4)  # 0 → −0.5, 범위의 반은 1
        self.assertTrue(torch.allclose(alive(env), torch.full((4,), 0.1)))
        for term, want in ((joint_position([0], "m"), env.world.qpos), (joint_velocity([0], "m/s"), env.world.qvel), (previous_action(1), env.action)):
            self.assertTrue(torch.equal(term.function(env), want))
        env.step(torch.full((4, 1), -1.0))
        self.assertEqual(action_change(env).tolist(), [0.0] * 4)

    def test_values_and_pictures_do_not_mix(self):
        value, picture, small = (ObservationTerm("t", size, "", None) for size in (2, (1, 4, 4), (1, 2, 2)))
        self.assertEqual((ObservationGroup([value, value]).size, ObservationGroup([picture, picture]).size), (4, (2, 4, 4)))
        for terms in ([value, picture], [picture, small]):
            with self.assertRaises(ValueError):
                ObservationGroup(terms)

    def test_wrong_observation_size_is_refused(self):
        env = CartEnv(cart_world())
        env.observations["policy"].terms[0].size = 2
        with self.assertRaises(ValueError):
            env.reset()


class WorldTest(unittest.TestCase):
    def check(self, world):
        geoms = [torch.tensor([world.model.geom(g).name == name for g in range(world.model.ngeom)], device=world.device) for name in ("cart", "wall")]
        start = torch.tensor([[0.0], [0.5], [0.95], [-1.0]], device=world.device)
        everyone = torch.ones(4, dtype=torch.bool, device=world.device)
        world.field("actuator_gainprm")[1, 0, 0] = 25.0  # 둘째 세상만 반의 속도
        world.set_state(everyone, start, torch.zeros(4, 1, device=world.device))
        beams = torch.tensor([[1.0, 0, 0], [-1.0, 0, 0]], device=world.device)
        distance = world.rays(world.model.body("cart").id, beams, (0,))
        self.assertTrue(torch.allclose(distance[:, 0].cpu(), torch.tensor([1.0, 0.5, 0.05, 2.0]), atol=1e-5))
        self.assertTrue(distance[:, 1].isinf().all())
        world.ctrl[:] = 0.5
        world.step(10)
        self.assertEqual(world.touching(*geoms).tolist(), [False, False, True, False])
        return world.qpos.cpu().clone()

    def test_cpu_and_warp_agree(self):
        cpu = self.check(cart_world())
        self.assertAlmostEqual(float(cpu[0, 0]), 2 * (float(cpu[1, 0]) - 0.5), places=4)
        if not torch.cuda.is_available():
            self.skipTest("CUDA 없음")
        self.assertTrue(torch.allclose(cpu, self.check(cart_world(warp=True)), atol=1e-4))


    @unittest.skipUnless(torch.cuda.is_available(), "CUDA 없음")
    def test_recorded_rays_keep_their_memory(self):
        """rays 를 기록한 뒤에 잡은 배열을 rays 가 건드리지 않고, 그 배열에 무엇을 써도 rays 가 그대로다."""
        world = cart_world(warp=True)
        beams = torch.tensor([[1.0, 0, 0], [-1.0, 0, 0]], device=world.device)
        look = lambda: world.rays(world.model.body("cart").id, beams, (0,)).clone()
        before = look()
        others = [world.wp.full(n, 0, dtype=int, device="cuda:0") for n in (2, 8, 24) for _ in range(8)]  # skip · geom · normal 의 크기
        self.assertTrue(torch.equal(look(), before))
        self.assertTrue(all((a.numpy() == 0).all() for a in others))


class CameraTest(unittest.TestCase):
    """앞 1 m 에 벽, 오른쪽 위에 상자 하나. 카메라는 body 에서 비켜 달렸고 body 는 90° 돌아 있다."""
    SCENE = """<mujoco><worldbody>
    <body name="head" pos="0 0 1" quat="0.7071067811865476 0 0 0.7071067811865476"><joint type="slide" axis="0 1 0"/><geom type="sphere" size="0.02" group="1"/>
    <camera name="eye" pos="0.3 0 0" xyaxes="0 -1 0 0 0 1" fovy="90"/></body>
    <geom name="wall" type="box" size="5 0.1 5" pos="0 1.4 0"/><geom name="box" type="box" size="0.1 0.05 0.1" pos="0.4 0.85 1.4"/>
    </worldbody></mujoco>"""

    def look(self, world):
        camera = DepthCamera(world, "eye", 8, 6, (0,), 3.0)
        world.set_state(torch.ones(2, dtype=torch.bool), torch.tensor([[0.0], [0.5]]), torch.zeros(2, 1))
        return camera.read()

    def check(self, seen):
        self.assertEqual(tuple(seen.shape), (2, 1, 6, 8))
        first = seen[0, 0]
        self.assertTrue(torch.allclose(first[3:], torch.full((3, 8), 1.0), atol=1e-4))  # 비스듬한 줄도 앞으로 잰 거리는 같다
        near = first < 0.9
        self.assertTrue(near[:3, 4:].any() and not near[:, :4].any() and not near[3:].any())  # 오른쪽 위에만
        self.assertAlmostEqual(float(first[near].min()), 0.5, places=4)

    def test_depth_is_where_it_should_be(self):
        model = mujoco.MjModel.from_xml_string(self.SCENE)
        cpu = self.look(CpuWorld(model, 2))
        self.check(cpu)
        self.assertFalse(torch.equal(cpu[0], cpu[1]))  # 옆으로 간 세상은 다르게 본다
        self.assertTrue(torch.allclose(cpu, self.look(WarpWorld(model, 2, 4, 8, device="cpu")), atol=1e-4))


class ExampleTest(unittest.TestCase):
    def test_a_policy_that_sees_learns_and_leaves(self):
        """examples/ 의 두 과제: 한두 번 배우고 정책 폴더로 나온다. 영상도 ONNX 의 입력이다."""
        sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
        for name, inputs in (("cart_pole", ["obs"]), ("cart_camera", ["obs", "camera"])):
            task = Task(name)
            cfg, agent = task.cfgs(["env.device=cpu", "env.scene.num_envs=4", "agent.num_steps_per_env=8"])
            with tempfile.TemporaryDirectory() as folder:
                trainer = Trainer(task.env(cfg), agent, folder)
                trainer.learn(2)
                self.assertLess(export(trainer.policy, task.env(cfg.play()), task, 1, 2, Path(folder) / "policy"), 1e-4)
                meta = yaml.safe_load((Path(folder) / "policy" / "policy.yaml").read_text())
                self.assertEqual([i["name"] for i in meta.get("images", [])], inputs[1:])
                sample = json.loads((Path(folder) / "policy" / "samples.json").read_text())[0]
                import onnxruntime
                session = onnxruntime.InferenceSession(Path(folder) / "policy" / "policy.onnx", providers=["CPUExecutionProvider"])
                self.assertEqual([i.name for i in session.get_inputs()], inputs)
                seen = {"obs": [sample["observation"]]} | {k: [v] for k, v in sample.get("images", {}).items()}
                self.assertEqual(sample["action"], session.run(None, {k: torch.tensor(v).numpy() for k, v in seen.items()})[0][0].tolist())


class ModelHashTest(unittest.TestCase):
    def test_same_world_same_hash_wherever_it_is(self):
        def make(folder, mesh, gap="", size="1"):
            Path(folder).mkdir()
            (Path(folder) / "m.stl").write_bytes(mesh)
            (Path(folder) / "world.xml").write_text(f'<mujoco>{gap}<asset><mesh name="m" file="{folder}/m.stl"/></asset><worldbody><geom size="{size}"/></worldbody></mujoco>')
            return model_sha256(Path(folder) / "world.xml")
        with tempfile.TemporaryDirectory() as t:
            here = make(f"{t}/a", b"mesh")
            self.assertEqual(here, make(f"{t}/b", b"mesh", "\n  "))
            self.assertNotEqual(here, make(f"{t}/c", b"other"))
            self.assertNotEqual(here, make(f"{t}/d", b"mesh", size="2"))


class BuiltTest(unittest.TestCase):
    def test_the_pages_are_built_from_these_sources(self):
        """artifacts/*-web 은 빌드한 것을 커밋한다: src/*-front 이 말하는 그대로인지 (node 없이)"""
        here = Path(__file__).parents[1]
        def digest(folder, names=None):
            total = hashlib.sha256()
            for name in names or sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file() and p.name not in (".DS_Store", "build.json")):
                total.update(name.encode() + b"\n" + (folder / name).read_bytes())
            return total.hexdigest()
        for page in ("board", "report"):
            front, web = here / "src" / f"{page}-front", here / "artifacts" / f"{page}-web"
            note = json.loads((web / "build.json").read_text())
            found = {"build": digest(front, ["build.mjs"]), "src": digest(front / "src"), "assets": digest(front / "assets"), "lang": digest(here / "configs/lang"), "built": digest(web)}
            if page == "report":  # 그래프는 보드의 것을 쓴다
                found["board"] = digest(here / "src/board-front/src") + digest(here / "src/board-front/assets")
            self.assertEqual({name: note[name] for name in found}, found, f"src/{page}-front/build.sh 을 돌린다")
            self.assertRegex(note["packages"], r"^[0-9a-f]{40}$")


class TrainTest(unittest.TestCase):
    def test_same_seed_learns_the_same(self):
        def learn(folder):
            torch.manual_seed(0)
            trainer = Trainer(CartEnv(cart_world()), CartAgentCfg(), folder)
            trainer.learn(2)
            return trainer.policy.state_dict()
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            first, again = learn(a), learn(b)
        self.assertTrue(all(torch.equal(first[k], again[k]) for k in first))

    @unittest.skipUnless(torch.backends.mps.is_available(), "애플 GPU 가 없다")
    def test_learns_on_the_apple_gpu(self):
        """물리는 CPU, 망은 GPU: 채점은 CPU 에서 받고, 저장한 것은 CPU 에서도 이어진다"""
        with tempfile.TemporaryDirectory() as folder:
            places = []
            trainer = Trainer(CartEnv(cart_world()), CartAgentCfg(device="mps"), folder, lambda policy, iteration, record: places.append({p.device.type for p in policy.parameters()}))
            trainer.learn(3)
            self.assertEqual(places, [{"cpu"}] * len(places))
            self.assertEqual({p.device.type for p in trainer.policy.parameters()}, {"mps"})
            saved = Path(folder) / "checkpoints" / "model_2.pt"
            again = Trainer(CartEnv(cart_world()), CartAgentCfg(), Path(folder) / "b")
            again.load(saved)
            self.assertTrue(all(torch.equal(v.cpu(), again.policy.state_dict()[k]) for k, v in trainer.policy.state_dict().items()))
            again.learn(1)
            self.assertEqual(load_policy(CartEnv(cart_world()), CartAgentCfg(device="mps"), saved)(again.runner.env.get_observations()).device.type, "cpu")

    def test_pictures_while_it_learns(self):
        """시계로 그리고, 보고서는 그 주소만 적고, 배우는 것은 그대로다"""
        def learn(folder, every):
            torch.manual_seed(0)
            env = CartEnv(cart_world())
            trainer = Trainer(env, CartAgentCfg(), folder, recorders=[Pictures(env, Path(folder) / "pictures", every)] if every else [])
            trainer.learn(2)
            return trainer.policy.state_dict()
        with tempfile.TemporaryDirectory() as plain, tempfile.TemporaryDirectory() as drawn, tempfile.TemporaryDirectory() as once:
            first, again = learn(plain, 0), learn(drawn, 1e-6)
            learn(once, 1000.0)
            self.assertTrue(all(torch.equal(first[k], again[k]) for k in first))
            self.assertFalse((Path(plain) / "pictures").exists())
            self.assertEqual(len(list((Path(once) / "pictures").glob("*.jpg"))), 1)
            folder = Path(drawn) / "pictures"
            shown = shots(folder)
            self.assertEqual([address for _, _, address in shown], [f"pictures/{path.name}" for path in sorted(folder.iterdir())])
            page = Report(drawn).write().read_text(encoding="utf-8")
            self.assertIn(shown[0][2], page)
            self.assertNotIn("data:image", page)  # 보고서에는 잰 것만
            self.assertEqual(shots(Path(plain) / "pictures"), [])

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg 가 없다")
    def test_videos_while_it_learns(self):
        """iteration 둘마다 하나, 한 판이 끝나면 끝난다. 배우는 것은 그대로다. 보드는 run 안의 것만 내준다"""
        def learn(folder, film):
            torch.manual_seed(0)
            env = CartEnv(cart_world())
            videos = [Videos(env, Path(folder) / "videos", 2, 2)] if film else []
            trainer = Trainer(env, CartAgentCfg(), folder, recorders=videos)
            trainer.learn(6)
            for video in videos:
                video.close()
            return trainer.policy.state_dict()
        with tempfile.TemporaryDirectory() as folder:
            runs = Path(folder) / "runs"
            first, again = learn(runs / "20270101-000000_plain", False), learn(runs / "20270102-000000_film", True)
            self.assertTrue(all(torch.equal(first[k], again[k]) for k in first))
            made = sorted((runs / "20270102-000000_film" / "videos").iterdir())
            self.assertEqual([path.suffix for path in made], [".mp4"] * len(made))
            self.assertGreaterEqual(len(made), 2)
            self.assertEqual(len({int(path.name[:6]) // 2 for path in made}), len(made))

            board = Board(runs)
            server = ThreadingHTTPServer(("127.0.0.1", 0), handler(board))
            threading.Thread(target=server.serve_forever, daemon=True).start()
            def ask(path, **headers):
                request = urllib.request.Request(f"http://127.0.0.1:{server.server_port}{path}", headers=headers)
                try:
                    return urllib.request.urlopen(request).read()
                except urllib.error.HTTPError as error:
                    return error.code
            self.assertEqual([run["name"] for run in json.loads(ask("/api/runs"))["runs"]], ["20270102-000000_film", "20270101-000000_plain"])
            whole = json.loads(ask("/api/log?run=20270102-000000_film"))
            self.assertEqual(len(whole["series"]["Loss/value"]), 6)
            self.assertEqual(json.loads(ask(f"/api/log?run=20270102-000000_film&after={whole['at']}"))["series"], {})
            film = f"/videos?run=20270102-000000_film&name={made[0].name}"
            self.assertEqual(ask(film), made[0].read_bytes())
            self.assertEqual(ask(film, Range="bytes=4-7"), b"ftyp")  # 조각으로도 준다: 아무 데나 돌려 보려면
            self.assertEqual(ask(film, Range="bytes=8-"), made[0].read_bytes()[8:])
            self.assertEqual(shots(made[0].parent)[0][2], f"videos/{made[0].name}")
            for bad in ("/videos?run=20270102-000000_film&name=../log.jsonl", "/api/log?run=../..", "/videos?run=..&name=1_1.mp4", "/log.jsonl"):
                self.assertEqual(ask(bad), 404, bad)
            self.assertEqual(ask("/api/runs", Host="evil.example"), 403)
            server.shutdown(), server.server_close()

    def test_train_resume_export_report(self):
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as folder:
            seen, first, second = [], Path(folder) / "a", Path(folder) / "b"
            Trainer(CartEnv(cart_world()), CartAgentCfg(), first, lambda policy, iteration, record: (seen.append(iteration), record("evaluate/score", iteration))).learn(3)
            self.assertEqual(sorted(set(seen)), [0, 2])
            self.assertEqual(Report(first).series()["evaluate/score"], [(0, 0.0), (2, 2.0)])
            trainer = Trainer(CartEnv(cart_world()), CartAgentCfg(), second)
            trainer.load(first / "checkpoints" / "model_0.pt")  # 중간 체크포인트: 그 뒤의 기록 (1, 2) 은 버린다
            saved = torch.load(first / "checkpoints" / "model_0.pt", weights_only=False)["actor_state_dict"]
            self.assertTrue(all(torch.equal(saved[k], v) for k, v in trainer.policy.state_dict().items()))
            trainer.learn(2)
            rows = [json.loads(line) for line in (second / "log.jsonl").read_text().splitlines()]
            self.assertEqual([r["iteration"] for r in rows if r["tag"] == "Loss/value"], [0, 1, 2])  # 곡선이 이어지고 겹치지 않는다

            trained = {"commit": "x", "seed": 1, "steps": 2, "model_sha256": "y"}
            self.assertLess(PolicyFolder(second / "policy").export(trainer.policy, trainer.env, "policy", "cart", trained, [{"raw": {"x": 0.5}, "observation": [0.5, 0.2]}]), 1e-4)
            self.assertEqual(sorted(p.name for p in (second / "policy").iterdir()), ["policy.onnx", "policy.yaml", "samples.json"])
            for file in (second / "policy").iterdir():  # 배운 컴퓨터의 경로가 없다
                for path in (b"/home/", str(Path(torch.__file__).parent).encode(), str(Path(__file__).parents[1]).encode()):
                    self.assertNotIn(path, file.read_bytes(), file.name)
            sample = json.loads((second / "policy" / "samples.json").read_text())[0]
            meta = yaml.safe_load((second / "policy" / "policy.yaml").read_text())
            self.assertEqual(meta["observations"], [{"name": "x", "size": 1, "unit": "m"}, {"name": "goal", "size": 1, "unit": "m"}])
            import onnxruntime
            session = onnxruntime.InferenceSession(second / "policy" / "policy.onnx", providers=["CPUExecutionProvider"])
            self.assertEqual(sample["action"], session.run(None, {"obs": torch.tensor([[0.5, 0.2]]).numpy()})[0][0].tolist())
            for x in (-1e3, 1e3):  # 터무니없는 입력에도 한계 안
                out = session.run(None, {"obs": torch.tensor([[x, -x]]).numpy()})[0]
                self.assertTrue(-0.5 <= out[0, 0] <= 1.5)

            report = Report(second)
            report.explain(["Loss/value", "evaluate/score"], ["score"], {"evaluate/score": Measure(1, "%", limit=0.5)}, {"en": {"evaluate/score": "Score </script><x>"}})
            groups, worlds = {"all": torch.ones(3, dtype=torch.bool), "hard": torch.tensor([False, True, True])}, torch.tensor([0.0, 1.0, 1.0])
            report.score({"score": worlds * 0}, groups, baseline="random")
            for iteration, result in ((2, worlds), (0, worlds * 0), (2, worlds)):  # 다시 채점하면 앞의 것을 바꾼다
                report.score({"score": result}, groups, iteration=iteration)
            self.assertEqual([(one["iteration"], one["baseline"], sum(one["values"]["score"])) for one in report.scores()], [(None, "random", 0), (0, None, 0), (2, None, 2)])
            self.assertEqual(report.scores()[0]["groups"], {"all": [0, 1, 2], "hard": [1, 2]})

            page = report.write([("그림", "<svg></svg>")]).read_text()
            said = page.split("window.REPORT = ")[1].split(";</script>")[0]  # 글 속의 </script> 에서 끊기지 않는다
            self.assertNotIn("<", said)
            run = json.loads(said)["run"]
            self.assertEqual((run["last"], run["headline"], run["measures"]["evaluate/score"], run["figures"]), (2, ["score"], [1, "%", 0.5], [["그림", "<svg></svg>"]]))
            self.assertEqual([i for i, _ in run["series"]["Loss/value"]], [0, 1, 2])
            self.assertNotIn(folder, said)
            self.assertEqual(Report(second).write().read_text(), page)  # 나중에 다시 만들어도 같다

            third = Report(Path(folder) / "c")  # 이어 배우기: 견줄 상대의 값이 같을 때만 앞의 채점을 잇는다
            third.run.mkdir()
            third.score({"score": worlds}, groups, baseline="random")
            third.carry(second)
            self.assertEqual(len(third.scores()), 1)
            third.score({"score": worlds * 0}, groups, baseline="random")
            third.carry(second)
            self.assertEqual(third.scores(), report.scores())


class LangTest(unittest.TestCase):
    def test_every_language_says_the_same_things(self):
        here = Path(__file__).parents[1]
        keys = lambda path: set(yaml.safe_load(path.read_text())["translation"])
        for folder in (here / "configs/lang", *here.glob("examples/*/lang")):
            self.assertEqual(keys(folder / "default.yaml"), keys(folder / "ko.yaml"), folder)
        found = lang.tables(lang.OURS)
        self.assertEqual(sorted(found), ["en", "ko"])
        self.assertEqual([tag for tag in COMMON if tag not in found["ko"]], [])
        for name, text in found["en"].items():  # 값이 들어갈 자리의 수
            self.assertEqual(text.count("%s"), found["ko"][name].count("%s"), name)
        code = "".join(path.read_text() for path in (here / "src/board-front/src").rglob("*.ts"))
        self.assertEqual([key for key in re.findall(r"\btr\('([\w./]+)'", code) if key not in found["en"]], [])



if __name__ == "__main__":
    unittest.main()
