"""GarrisonLive can read the screen with the bridge of another project. The OPS15 player never does (agent.py puts NoBridge in its place),
so that bridge is not part of this repository; only its name is needed for the import."""


class HongxueVisionBridge:
    def __init__(self, *_, **__):
        raise RuntimeError("not included")
