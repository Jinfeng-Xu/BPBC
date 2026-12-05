import argparse


def get_main_arguments(parser):
    """Task and path arguments."""
    parser.add_argument(
        "--model_name",
        default="bpbc_sasrec",
        choices=[
            "bert4rec",
            "gru4rec",
            "sasrec_seq",
            "bpbc_sasrec",
            "bpbc_bert4rec",
            "bpbc_gru4rec",
        ],
        type=str,
        help="Backbone or BPBC-enhanced backbone.",
    )
    parser.add_argument("--dataset", default="yelp", choices=["yelp", "yelp_paper", "fashion", "beauty"])
    parser.add_argument("--inter_file", default="inter", type=str)
    parser.add_argument("--pretrain_dir", type=str, default="sasrec_seq")
    parser.add_argument("--output_dir", default="./saved/", type=str)
    parser.add_argument("--check_path", default="", type=str)
    parser.add_argument("--do_test", default=False, action="store_true")
    parser.add_argument("--do_emb", default=False, action="store_true")
    parser.add_argument("--do_group", default=False, action="store_true")
    parser.add_argument("--ts_user", type=int, default=10)
    parser.add_argument("--ts_item", type=int, default=20)
    return parser


def get_model_arguments(parser):
    """Model and BPBC arguments."""
    parser.add_argument("--hidden_size", default=64, type=int)
    parser.add_argument("--trm_num", default=2, type=int)
    parser.add_argument("--num_heads", default=1, type=int)
    parser.add_argument("--num_layers", default=1, type=int)
    parser.add_argument("--cl_scale", type=float, default=0.1)
    parser.add_argument("--tau", default=1, type=float)
    parser.add_argument("--dropout_rate", default=0.5, type=float)
    parser.add_argument("--max_len", default=200, type=int)
    parser.add_argument("--mask_prob", type=float, default=0.6)
    parser.add_argument("--aug", default=False, action="store_true")
    parser.add_argument("--aug_seq", default=False, action="store_true")
    parser.add_argument("--aug_seq_len", default=0, type=int)
    parser.add_argument("--aug_file", default="inter", type=str)
    parser.add_argument("--train_neg", default=1, type=int)
    parser.add_argument("--test_neg", default=100, type=int)
    parser.add_argument("--suffix_num", default=5, type=int)
    parser.add_argument("--prompt_num", default=2, type=int)
    parser.add_argument("--freeze", default=False, action="store_true")
    parser.add_argument("--freeze_emb", default=False, action="store_true")
    parser.add_argument("--alpha", default=0.1, type=float)
    parser.add_argument("--beta", default=0.1, type=float)
    parser.add_argument("--llm_emb_file", default="itm_emb_np", type=str)
    parser.add_argument("--expert_num", default=1, type=int)
    parser.add_argument("--layer_num", default=2, type=int)
    parser.add_argument("--keep_rate", default=0.8, type=float)
    parser.add_argument("--reg_weight", default=1e-6, type=float)

    parser.add_argument("--bpbc_item_pop_file", default="", type=str)

    parser.add_argument("--bpbc_candcalib_alpha", default=0.0, type=float)
    parser.add_argument("--bpbc_candcalib_num", default=16, type=int)
    parser.add_argument("--bpbc_candcalib_pool", default=128, type=int)
    parser.add_argument("--bpbc_candcalib_dim", default=64, type=int)
    parser.add_argument("--bpbc_candcalib_temp", default=1.0, type=float)
    parser.add_argument("--bpbc_candcalib_warmup_steps", default=0, type=int)
    parser.add_argument("--bpbc_candcalib_ramp_steps", default=0, type=int)
    parser.add_argument("--bpbc_candcalib_delta_cap", default=0.0, type=float)
    parser.add_argument("--bpbc_candcalib_delta_l2", default=0.0, type=float)
    parser.add_argument("--bpbc_candcalib_gap_cutoff", default=2.5, type=float)
    parser.add_argument("--bpbc_candcalib_gap_temp", default=1.0, type=float)
    parser.add_argument("--bpbc_candcalib_boundary_low", default=0.0, type=float)
    parser.add_argument("--bpbc_candcalib_boundary_high", default=0.0, type=float)
    parser.add_argument("--bpbc_candcalib_boundary_temp", default=1.0, type=float)
    parser.add_argument("--bpbc_candcalib_min_pop", default=0.0, type=float)
    parser.add_argument("--bpbc_candcalib_max_pop", default=0.0, type=float)
    parser.add_argument("--bpbc_candcalib_pop_temp", default=0.5, type=float)

    parser.add_argument("--bpbc_tailrescue_alpha", default=0.0, type=float)
    parser.add_argument("--bpbc_tailrescue_num", default=16, type=int)
    parser.add_argument("--bpbc_tailrescue_pool", default=128, type=int)
    parser.add_argument("--bpbc_tailrescue_dim", default=64, type=int)
    parser.add_argument("--bpbc_tailrescue_temp", default=1.0, type=float)
    parser.add_argument("--bpbc_tailrescue_delta_cap", default=0.0, type=float)
    parser.add_argument("--bpbc_tailrescue_delta_l2", default=0.0, type=float)
    parser.add_argument("--bpbc_tailrescue_max_pop", default=10.0, type=float)
    parser.add_argument("--bpbc_tailrescue_pop_temp", default=0.5, type=float)
    parser.add_argument("--bpbc_tailrescue_gap_cutoff", default=0.0, type=float)
    parser.add_argument("--bpbc_tailrescue_gap_temp", default=1.0, type=float)
    parser.add_argument("--bpbc_tailrescue_warmup_steps", default=0, type=int)
    parser.add_argument("--bpbc_tailrescue_ramp_steps", default=0, type=int)
    return parser


def get_train_arguments(parser):
    """Training arguments."""
    parser.add_argument("--train_batch_size", default=512, type=int)
    parser.add_argument("--lr", default=0.001, type=float)
    parser.add_argument("--l2", default=0, type=float)
    parser.add_argument("--num_train_epochs", default=100, type=float)
    parser.add_argument("--lr_dc_step", default=1000, type=int)
    parser.add_argument("--lr_dc", default=0, type=float)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--watch_metric", type=str, default="NDCG@10")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_cuda", action="store_true")
    parser.add_argument("--gpu_id", default=0, type=int)
    parser.add_argument("--num_workers", default=0, type=int)
    parser.add_argument("--log", default=False, action="store_true")
    parser.add_argument("--debug_max_train_batches", default=0, type=int)
    parser.add_argument("--debug_max_eval_batches", default=0, type=int)
    parser.add_argument("--dump_eval_details", default="", type=str)
    parser.add_argument("--eval_on_valid", default=False, action="store_true")
    return parser
