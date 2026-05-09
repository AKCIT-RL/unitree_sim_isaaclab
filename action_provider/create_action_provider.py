from action_provider.action_provider_dds import DDSActionProvider


from action_provider.action_provider_replay import FileActionProviderReplay

from action_provider.action_provider_wh_dds import DDSRLActionProvider
from offline_rl.action_provider_bc_torch import TorchBCActionProvider
from offline_rl.action_provider_bc_vision import (
    TorchVisionBCActionProvider,
    is_vision_checkpoint,
)
from pathlib import Path


def _resolve_uses_vision(args) -> bool:
    flag = str(getattr(args, "policy_uses_vision", "auto")).lower()
    if flag == "true":
        return True
    if flag == "false":
        return False
    policy_path = getattr(args, "policy", None) or getattr(args, "policy_checkpoint", None)
    if not policy_path:
        return False
    return is_vision_checkpoint(Path(str(policy_path)).expanduser())


def create_action_provider(env,args):
    """create action provider based on parameters"""
    if args.action_source == "dds":
        return DDSActionProvider(
            env=env,
            args_cli=args
        )
    elif args.action_source == "dds_wholebody":
        return DDSRLActionProvider(
            env=env,
            args_cli=args
        )
    elif args.action_source == "replay":
        return FileActionProviderReplay(env=env,args_cli=args)
    elif args.action_source == "policy":
        if _resolve_uses_vision(args):
            return TorchVisionBCActionProvider(env=env, args_cli=args)
        return TorchBCActionProvider(env=env, args_cli=args)
    else:
        print(f"unknown action source: {args.action_source}")
        return None