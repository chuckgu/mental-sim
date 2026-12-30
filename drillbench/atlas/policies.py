"""Scripted reference tasks using only time, encoders and a planned stop."""

POLICIES = ("fixed", "planned", "fine_stop", "margin", "exchange", "sham", "stress", "blade")


class Controller:
    def __init__(self, name, bias=0):
        self.bias = bias
        if name not in POLICIES:
            raise ValueError("Policy")
        self.name = name
        self.mode = "approach"
        self.n = 0

    def act(self, e):
        name = self.name
        z = e.arm.tip[2]
        if name == "blade":
            return (
                "mount_blade"
                if e.k < 1
                else "lower"
                if e.k < 5
                else "slice"
                if e.k < 13
                else "cranial"
                if e.k < 18
                else "lift"
                if e.k < 23
                else "hold"
            )
        if self.mode == "approach":
            if name in ("fixed", "stress"):
                if e.k < (28 if name == "fixed" else 55):
                    return "drill"
            else:
                gap = z - (e.bone.limit + self.bias + float(name == "margin"))
                if name == "planned":
                    if gap > 1.65:
                        return "drill"
                elif gap > 2.55:
                    return "drill"
                elif gap > 1.55:
                    return "fine"
            self.mode = "retract"
        if self.mode == "retract":
            if z < 38.5 or e.rotor > 0.05:
                return "lift"
            if name not in ("exchange", "sham"):
                return "hold"
            if e.tool != "probe":
                return "mount_probe"
            self.mode = "return"
        if self.mode == "return":
            if z > e.bone.limit + 2.05 and e.status != "bone":
                return "lower"
            self.mode = "dwell"
        self.n += 1
        if self.n <= 8:
            return "heat" if name == "exchange" else "hold"
        if self.n <= 13:
            return "rinse"
        return "lift" if z < 38.5 else "hold"
