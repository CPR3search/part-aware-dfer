import runpy
import sys

COMMANDS = {
    "ferv39k": "partaware.training.matched.ferv39k",
    "levers": "partaware.training.matched.levers",
    "backbones": "partaware.training.matched.backbones",
    "controls1": "partaware.training.controls.controls1",
    "controls2": "partaware.training.controls.controls2",
    "controls3": "partaware.training.controls.controls3",
    "controls5": "partaware.training.controls.controls5",
    "partition": "partaware.training.controls.partition",
    "x": "partaware.training.ablations.x",
    "x2b": "partaware.training.ablations.x2b",
    "r13": "partaware.training.ablations.r13",
    "tuning-ens": "partaware.training.tuning.tuning_ens",
    "pm-select": "partaware.training.tuning.pm_select",
    "crema": "partaware.training.crema",
    "cost": "partaware.training.cost",
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print("usage: python -m partaware.training <command> [arguments]")
        print("commands: " + ", ".join(COMMANDS))
        raise SystemExit(2)
    module = COMMANDS[sys.argv.pop(1)]
    sys.argv[0] = module
    runpy.run_module(module, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
