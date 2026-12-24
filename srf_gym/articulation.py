"""MJCF 안의 로봇: 이름 → qpos · qvel · ctrl 의 번호."""


class Articulation:
    def __init__(self, model, root):
        """root: 자유 관절이 달린 body."""
        self.model = model
        free = model.body(root).jntadr[0]
        self.root_q, self.root_v = int(model.jnt_qposadr[free]), int(model.jnt_dofadr[free])

    def joint_q(self, *names):
        return [int(self.model.joint(name).qposadr[0]) for name in names]

    def joint_v(self, *names):
        return [int(self.model.joint(name).dofadr[0]) for name in names]

    def actuators(self, *names):
        return [self.model.actuator(name).id for name in names]
