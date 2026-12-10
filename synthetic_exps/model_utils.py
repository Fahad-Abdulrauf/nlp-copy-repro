import importlib.util
import os


def _lstm_class():
    # Load the file directly. Importing the models package also imports the
    # GPT-NeoX forks, which need transformers.
    path = os.path.join(os.path.dirname(__file__), "models", "lstm.py")
    spec = importlib.util.spec_from_file_location("synthetic_lstm", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.LSTM


def get_model(args, tokenizer):

    if args.model in ["T_nope", "T_rope", "T_alibi", "T_hard_alibi"]:
        from models import (
            GPTNeoXAlibiForCausalLM,
            GPTNeoXHardAlibiForCausalLM,
            GPTNeoXNoPEForCausalLM,
        )
        from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

    if args.model in ["T_nope","T_rope","T_alibi"]:
        config = GPTNeoXConfig(
                    bos_token_id=0,
                    eos_token_id=0,
                    hidden_size=args.hidden_size,
                    intermediate_size=args.hidden_size*4,
                    num_attention_heads=args.heads,
                    num_hidden_layers=args.layers,
                    vocab_size=len(tokenizer),
                    )
    elif args.model == "T_hard_alibi":
        config = GPTNeoXConfig(
                    bos_token_id=0,
                    eos_token_id=0,
                    hidden_size=args.hidden_size,
                    intermediate_size=args.hidden_size*4,
                    num_attention_heads=args.heads,
                    num_hidden_layers=args.layers,
                    num_masked_heads=args.num_masked_heads,
                    vocab_size=len(tokenizer),
                    )
    
    if args.model=="T_rope":
        model = GPTNeoXForCausalLM(config)
    elif args.model=="T_nope":
        model = GPTNeoXNoPEForCausalLM(config)
    elif args.model=="T_alibi":
        model = GPTNeoXAlibiForCausalLM(config)
    elif args.model=="T_hard_alibi":
        model = GPTNeoXHardAlibiForCausalLM(config)
    elif args.model=="mamba":
        # Imported here so LSTM / data tests can import this module without mamba-ssm.
        # mamba-ssm 2.2 takes a MambaConfig. 1.x took d_model / n_layer as keywords.
        from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
        try:
            from mamba_ssm.models.config_mamba import MambaConfig
        except ImportError:
            MambaConfig = None
        if MambaConfig is not None:
            model = MambaLMHeadModel(
                MambaConfig(
                    d_model=args.hidden_size,
                    n_layer=args.layers,
                    vocab_size=len(tokenizer),
                    ssm_cfg={"d_state": args.state_dim},
                )
            )
        else:
            model = MambaLMHeadModel(
                   d_model=args.hidden_size,
                   n_layer=args.layers,
                   ssm_cfg={"d_state": args.state_dim},
                   vocab_size=len(tokenizer),
                   )
    elif args.model=="lstm":
        # Authors hardcode 0.65. The paper never states a dropout. Callers can override.
        LSTM = _lstm_class()
        model = LSTM(
                embedding_dim=args.hidden_size,
                vocab_size=len(tokenizer),
                num_layers=args.layers,
                dropout_rate=getattr(args, "dropout", 0.65),
                )
    
        
    return model


