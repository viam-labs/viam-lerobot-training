"""G2 simulation preset for the converter's fixed-rate layout."""

from math import pi


def capture_layout(args):
    try:
        from viam_sequence_to_lerobot.layout import Field, Layout
    except ModuleNotFoundError as exc:
        if exc.name != "viam_sequence_to_lerobot.layout":
            raise
        raise SystemExit("input_layout=g2 requires a training image with configurable capture layouts") from exc

    def joints(component, label, count):
        names = tuple(f"{label}.joint{i+1}" for i in range(count))
        return Field(component, "JointPositions", "positions.values", names, scale=pi / 180)

    def jaw(component, label):
        return Field(component, "IsHoldingSomething", "meta.jaw", (label + ".pos",),
                     divide_by="meta.closed", clip=(0, 1))

    upper = (
        joints(args.arms[0], "left_arm", 7), jaw(args.grippers[0], "left_gripper"),
        joints(args.arms[1], "right_arm", 7), jaw(args.grippers[1], "right_gripper"),
        joints("body", "body", 5), joints("head", "head", 3),
    )
    state = (*upper,
             Field("odometry", "LinearVelocity", "linear_velocity.y", ("base.vx",)),
             Field("odometry", "AngularVelocity", "angular_velocity.z", ("base.wz",), scale=pi / 180))
    cameras = dict(zip(("head", "left_wrist", "right_wrist"), args.cameras, strict=True))
    if args.base_target == "velocity":
        return Layout(cameras, state, robot_type="agibot_g2")

    # MuJoCo +Y is forward, -X is left. Retain current and next world poses
    # until the reader knows which observation starts the action window.
    def pose(names):
        return tuple(Field("base", "DoCommand", f"docommand_output.pose.{key}", (name,), scale=scale)
                     for name, key, scale in zip(names, ("y", "x", "theta"), (.001, -.001, pi / 180), strict=True))

    return Layout(cameras, state, action=(*upper, *pose(("base.dx", "base.dy", "base.dyaw"))),
                  extra={"base_origin": pose(("x", "y", "yaw"))}, robot_type="agibot_g2")
