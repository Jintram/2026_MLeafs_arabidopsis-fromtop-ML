
"""Helper for the command line runners (cli_phase3_*.py, cli_phase4_*.py).

Code written by Claude Opus 5.5 (Anthropic).
"""

################################################################################
# %% Libraries

import ast

################################################################################
# %% Command line arguments


def set_config_params(config, list_args):
    """Set config fields from a list like ["--min_value", "30", "--gamma", "0.7"].

    Text fields take the value as is, other values are read as Python values, e.g.
    True, 0.7 or "(0, 60)". Unknown names and missing values give an error.
    """

    # Go over the pairs of names and values
    for arg_name, arg_value in zip(list_args[::2], list_args[1::2], strict=True):
        # arg_name, arg_value = "--gamma", "0.7"  # debug
        param_name = arg_name.removeprefix("--")

        # Convert the value, unless the field holds text
        if isinstance(getattr(config, param_name), str):
            param_value = arg_value
        else:
            param_value = ast.literal_eval(arg_value)

        # Set it in the config
        setattr(config, param_name, param_value)
        print(f"Set {param_name} = {param_value}")

    return config
