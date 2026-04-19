"""CLI argument definitions for Geminet. Mirrors figret_helper.py patterns."""

import argparse


def add_default_args(parser):
    parser.add_argument('--topo_name', type=str, default='Facebook_tor_a',
                        help='Topology name (must exist under Data/)')
    parser.add_argument('--paths_file', type=str, default='tunnels.txt',
                        help='Candidate path file (tunnels.txt or similar)')
    parser.add_argument('--mode', type=str, default='train',
                        choices=['train', 'test'])
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--epochs', type=int, default=10)

    # Geminet-specific
    parser.add_argument('--num_iter', type=int, default=5,
                        help='Number of dual-variable (MLP2) update iterations')
    parser.add_argument('--num_layer', type=int, default=3,
                        help='MLP hidden-layer depth for MLP1 and MLP2')
    parser.add_argument('--hidden_dim', type=int, default=128,
                        help='MLP hidden dimension')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='Learning rate')
    parser.add_argument('--alpha', type=float, default=1.0,
                        help='Congestion-aware loss weight (paper: 1.0 = MLU minimization)')
    parser.add_argument('--temperature', type=float, default=1.0,
                        help='Softmin temperature for path split decoding')
    parser.add_argument('--sub_tm_ratio', type=float, default=1.0,
                        help='Fraction of history TMs to use per epoch (for memory reduction)')
    parser.add_argument('--demand_scale', type=float, default=1.0,
                        help='Global demand scaling factor (e.g. 0.2 to reduce MLU by 5x)')

    # Optional
    parser.add_argument('--opt_name', type=str, default='',
                        help='Suffix for saving/loading model checkpoint')
    parser.add_argument('--seed', type=int, default=521000)
    parser.add_argument('--resume', action='store_true',
                        help='Resume training from latest checkpoint')
    parser.add_argument('--run_id', type=str, default='',
                        help='Run identifier for checkpoint naming (auto-generated if not set)')
    return parser


def parse_args(args=None):
    parser = argparse.ArgumentParser(description='Geminet: learned TE via dual variables')
    parser = add_default_args(parser)
    return parser.parse_args(args)
