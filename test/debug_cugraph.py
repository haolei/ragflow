
import os
import cudf
import dask_cudf
import cugraph
import cugraph.dask as dcg
from dask.distributed import Client
from dask_cuda import LocalCUDACluster

def check():
    cluster = LocalCUDACluster(n_workers=1, CUDA_VISIBLE_DEVICES="4")
    client = Client(cluster)
    import cugraph.dask.comms as dask_comms
    if not dask_comms.comms.is_initialized():
        dask_comms.comms.initialize(p2p=True)
    try:
        df = cudf.DataFrame({'s':['a','b'], 't':['b', 'c']})
        ddf = dask_cudf.from_cudf(df, npartitions=1)
        G = cugraph.Graph()
        G.from_dask_cudf_edgelist(ddf, source='s', destination='t', renumber=True)
        print(f"Graph renumbered: {getattr(G, 'renumbered', False)}")
        res = dcg.weakly_connected_components(G)
        print('WCC Columns:', res.columns.tolist())
        print('WCC Dtypes:\n', res.dtypes)
        
        res_leiden = dcg.leiden(G)
        if isinstance(res_leiden, tuple):
            print('Leiden is a tuple of length:', len(res_leiden))
            res_leiden_df = res_leiden[0]
            print('Leiden[0] type:', type(res_leiden_df))
            print('Leiden Columns:', res_leiden_df.columns.tolist())
            print('Leiden Dtypes:\n', res_leiden_df.dtypes)
        else:
            print('Leiden Columns:', res_leiden.columns.tolist())
            print('Leiden Dtypes:\n', res_leiden.dtypes)
        print('Sample:\n', res.compute().head())
    finally:
        client.close()
        cluster.close()

if __name__ == "__main__":
    check()
