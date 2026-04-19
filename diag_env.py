import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geminet_helper import parse_args
from src.geminet_env import GeminetEnv

props = parse_args(['--topo_name', 'asn', '--mode', 'train'])
env = GeminetEnv(props)

print('num_paths:', env.num_paths)
print('num_commodities:', env.num_commodities)
print('comm_slices count:', len(env.comm_slices))
zeros = sum(1 for s, k in env.comm_slices if k == 0)
print('commodities with 0 paths:', zeros)
total_in_slices = sum(k for s, k in env.comm_slices)
print('total paths in slices:', total_in_slices)
print('path_to_edges_t shape:', env.path_to_edges_t.shape)
print('commodity_to_paths_t shape:', env.commodity_to_paths_t.shape)
