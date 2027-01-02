"""The compiler gets the kernels of a module in one order, however Warp holds them."""

from importlib import import_module
import unittest

from warp._src.context import ModuleHasher

from drillbench import kernels
from drillbench.kernels import wp


def names(module):
    return [k.key for k in wp.get_module(module)._get_live_kernels()]


class Tests(unittest.TestCase):
    def test_every_kernel_behind_the_published_numbers_has_its_place(self):
        for module, first in kernels.FIRST.items():
            with self.subTest(module):
                import_module(module)
                first = first.split()
                self.assertEqual(names(module)[: len(first)], first)

    def test_same_order_however_they_are_held(self):
        import_module("drillbench.studio.current")
        module = wp.get_module("drillbench.studio.current")
        held, want = module._live_kernels, names(module.name)
        some = list(held)
        try:
            for i in range(len(some)):
                module._live_kernels = some[i:] + some[:i]
                self.assertEqual(names(module.name), want)
        finally:
            module._live_kernels = held

    def test_what_was_compiled_in_another_order_is_not_taken(self):
        """It lies in the cache under the name that Warp gives it by itself."""
        import_module("drillbench.studio.reflection")
        module = wp.get_module("drillbench.studio.reflection")
        options = module.resolve_options(wp.config)
        self.assertEqual(options.pop("kernel_order"), 1)
        held = module._get_live_kernels()
        usual = ModuleHasher(held, options).get_hash()
        self.assertEqual(ModuleHasher(held[::-1], options).get_hash(), usual)
        self.assertNotEqual(module.hash_module(), usual)

    def test_others_follow_by_name(self):
        class Kernel:
            def __init__(self, key):
                self.key = key

        some = [Kernel(k) for k in ("_zebra", "_carry", "_ant", "_forward")]
        for module, want in (
            ("drillbench.studio.reflection", "_forward _carry _ant _zebra"),
            ("a.new.module", "_ant _carry _forward _zebra"),
        ):
            found = kernels.order(module, some)
            self.assertEqual([k.key for k in found], want.split())


if __name__ == "__main__":
    unittest.main()
