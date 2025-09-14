import os
import time

import math
import numpy as np
import pandas as pd
import h5py
from sklearn.preprocessing import normalize

from config import FILE_TYPE, BASE_FILE_PATH, IS_UINT8, IF_NORMALIZE, HDF5_BASE, TOTAL_VECTOR_COUNT, IMPORT_CHUNK_SIZE, \
    METRIC_TYPE, NLIST, PQ_M, N_TREE, EFCONSTRUCTION, HNSW_M, DIM_BINARY, INDEX_MODE, GPU_IDS, ASCEND_DEVICE_ID, MULTI_GPU_MODE, \
    GPU_SHARD_TYPE, MULTI_GPU_RESULT_MERGE_USE_GPU, K_FACTOR, REFINEPQ_M, ROTATE, QUERY_FILE_PATH, HDF5_QUERY, USE_K_SELECTION, \
    USE_K_SELECTION_SORT_2TH, USE_PRECOMPUTED, USE_FLOAT16
from logs import LOGGER


def load_csv_data(filename):
    # filename = BASE_FILE_PATH + "/" + filename
    data = pd.read_csv(filename, header=None)
    data = np.array(data)
    if IS_UINT8:
        data = (data + 0.5) / 255
    if IF_NORMALIZE:
        data = normalize(data)
    data = data.tolist()
    return data


def csv_to_milvus(collection_name, client):
    filenames = os.listdir(BASE_FILE_PATH)
    filenames.sort()
    total_insert_time = 0
    collection_rows = client.count(collection_name)
    for filename in filenames:
        fname = os.path.join(BASE_FILE_PATH, filename)
        vectors = load_csv_data(fname)
        vectors_ids = list(range(collection_rows, collection_rows + len(vectors)))
        time_add_start = time.time()
        ids = client.insert(collection_name, vectors, vectors_ids)
        total_insert_time = total_insert_time + time.time() - time_add_start
        collection_rows = collection_rows + len(ids)
        print(filename, " insert time: ", time.time() - time_add_start)
    client.flush(collection_name)
    client.count(collection_name)
    print("total insert time: ", total_insert_time)


def load_fvecs_data(base_len, idx, fname):
    begin_num = base_len * idx
    x = np.memmap(fname, dtype='uint8', mode='r')
    d = x[:4].view('int32')[0]
    data = x.view('float32').reshape(-1, d + 1)[begin_num:(begin_num + base_len), 1:]
    if IF_NORMALIZE:
        data = normalize(data)
    data = data.tolist()
    return data


def fvecs_to_milvus(collection_name, client):
    fname = BASE_FILE_PATH
    count = 0
    total_insert_time = 0
    while count < math.ceil(TOTAL_VECTOR_COUNT / IMPORT_CHUNK_SIZE):
        vectors = load_fvecs_data(IMPORT_CHUNK_SIZE, count, fname)
        vectors_ids = list(range(count * IMPORT_CHUNK_SIZE, (count + 1) * IMPORT_CHUNK_SIZE))
        time_add_start = time.time()
        _ = client.insert(collection_name, vectors, vectors_ids)
        total_insert_time = total_insert_time + time.time() - time_add_start
        print(count * IMPORT_CHUNK_SIZE, (count + 1) * IMPORT_CHUNK_SIZE, 'time:',
              time.time() - time_add_start)
        count = count + 1
    client.flush(collection_name)
    client.count(collection_name)
    print("total insert time: ", total_insert_time)


def load_npy_data(filename):
    data = np.load(filename)
    if IS_UINT8:
        data = (data + 0.5) / 255
    if IF_NORMALIZE:
        data = normalize(data)
    data = data.tolist()
    return data


def npy_to_milvus(collection_name, client):
    filenames = os.listdir(BASE_FILE_PATH)
    filenames.sort()
    total_insert_time = 0
    collection_rows = client.count(collection_name)
    for filename in filenames:
        vectors = load_npy_data(os.path.join(BASE_FILE_PATH, filename))
        vectors_ids = list(range(collection_rows, collection_rows + len(vectors)))
        time_add_start = time.time()
        ids = client.insert(collection_name, vectors, vectors_ids)
        total_insert_time = total_insert_time + time.time() - time_add_start
        print(filename, "insert rows", len(ids), " insert milvus time: ", time.time() - time_add_start)
        collection_rows = collection_rows + len(ids)
    client.flush(collection_name)
    client.count(collection_name)
    print("total insert time: ", total_insert_time)


def load_bvecs_data(base_len, idx, fname):
    begin_num = base_len * idx
    x = np.memmap(fname, dtype='uint8', mode='r')
    d = x[:4].view('int32')[0]
    data = x.reshape(-1, d + 4)[begin_num:(begin_num + base_len), 4:]
    data = (data + 0.5) / 255
    if IF_NORMALIZE:
        data = normalize(data)
    data = data.tolist()
    return data


def bvecs_to_milvus(collection_name, client):
    fname = BASE_FILE_PATH
    count = 0
    total_insert_time = 0
    collection_rows = client.count(collection_name)
    while count < math.ceil(TOTAL_VECTOR_COUNT / IMPORT_CHUNK_SIZE):
        vectors = load_bvecs_data(IMPORT_CHUNK_SIZE, count, fname)
        vectors_ids = list(range(collection_rows, collection_rows + len(vectors)))
        time_add_start = time.time()
        ids = client.insert(collection_name, vectors, vectors_ids)
        print(count * IMPORT_CHUNK_SIZE, (count + 1) * IMPORT_CHUNK_SIZE, 'time:',
              time.time() - time_add_start)
        total_insert_time = total_insert_time + time.time() - time_add_start
        count = count + 1
        collection_rows = collection_rows + len(ids)
    client.flush(collection_name)
    client.count(collection_name)
    print(f"total insert time: {total_insert_time}")


def load_hdf5_data(base_len, idx, fname, dataset):
    begin_num = base_len * idx
    f = h5py.File(fname, "r")
    data = f[dataset]
    if IF_NORMALIZE:
        data = normalize(data[begin_num:(begin_num + base_len)])
    data = data[begin_num:(begin_num + base_len)].tolist()
    return data


def hdf5_to_milvus(collection_name, client):
    fname = BASE_FILE_PATH
    count = 0
    total_insert_time = 0
    collection_rows = client.count(collection_name)
    while count < math.ceil(TOTAL_VECTOR_COUNT / IMPORT_CHUNK_SIZE):
        vectors = load_hdf5_data(IMPORT_CHUNK_SIZE, count, fname, HDF5_BASE)
        vectors_ids = list(range(collection_rows, collection_rows + len(vectors)))
        time_add_start = time.time()
        ids = client.insert(collection_name, vectors, vectors_ids)
        print(count * IMPORT_CHUNK_SIZE, (count + 1) * IMPORT_CHUNK_SIZE, 'time:',
              time.time() - time_add_start)
        total_insert_time = total_insert_time + time.time() - time_add_start
        count = count + 1
        collection_rows = collection_rows + len(ids)
    client.flush(collection_name)
    client.count(collection_name)
    print(f"total insert time: {total_insert_time}")


def insert_data(client, collection_name):
    if FILE_TYPE[0] == 'npy':
        npy_to_milvus(collection_name, client)
    if FILE_TYPE[0] == 'csv':
        csv_to_milvus(collection_name, client)
    if FILE_TYPE[0] == 'bvecs':
        bvecs_to_milvus(collection_name, client)
    if FILE_TYPE[0] == 'fvecs':
        fvecs_to_milvus(collection_name, client)
    if FILE_TYPE[0] == 'hdf5':
        hdf5_to_milvus(collection_name, client)


def get_nq_vec(query):
    if FILE_TYPE[0] == 'npy':
        data = np.load(QUERY_FILE_PATH)
        data = data.tolist()
    if FILE_TYPE[0] == 'csv':
        data = load_csv_data(QUERY_FILE_PATH)
    if FILE_TYPE[0] == 'bvecs':
        data = load_bvecs_data(query, 0, QUERY_FILE_PATH)
    if FILE_TYPE[0] == 'fvecs':
        data = load_fvecs_data(query, 0, QUERY_FILE_PATH)
    if FILE_TYPE[0] == 'hdf5':
        data = load_hdf5_data(query, 0, QUERY_FILE_PATH, HDF5_QUERY)
    if query!=-1 and len(data) > query:
        return data[0:query]

    LOGGER.info(f'There is only {len(data)}*{len(data[0])} vectors')
    return data

# must pass index_mode
def params_add_index_mode(params, INDEX_MODE):
    params["index_mode"] = INDEX_MODE

def get_index_params(index_type):
    if index_type == 'FLAT':
        if INDEX_MODE == 'GPU':
            params= {"gpu_id":0}
        else:
            params= {}
        params_add_index_mode(params, INDEX_MODE)
        if (params["index_mode"] == "ASCEND"):
            params["ascend_device_id"] = ASCEND_DEVICE_ID
        index_param = {"index_type": index_type, "metric_type": METRIC_TYPE, "params": params}
    
    elif index_type == 'IVF_FLAT':
        if INDEX_MODE == 'CPU' or INDEX_MODE == 'ASCEND':
            params = {"nlist": NLIST}
        else:
            params = {"nlist": NLIST,"gpu_id":0}
        params_add_index_mode(params, INDEX_MODE)
        index_param = {"index_type": index_type, "metric_type": METRIC_TYPE, "params": params}
    
    elif index_type == 'HNSW':
        params = {"M": HNSW_M, "efConstruction": EFCONSTRUCTION}
        params_add_index_mode(params, INDEX_MODE)
        index_param = {"index_type": index_type, "metric_type": METRIC_TYPE, "params": params}
    
    elif index_type == 'ANNOY':
        params = {"n_trees": N_TREE}
        params_add_index_mode(params, INDEX_MODE)
        index_param = {"index_type": index_type, "metric_type": METRIC_TYPE, "params": params}
    
    elif index_type == 'IVF_SQ8':
        params = {"nlist": NLIST}
        params_add_index_mode(params, INDEX_MODE)
        index_param = {"index_type": index_type, "metric_type": METRIC_TYPE, "params": params}
    
    elif index_type == 'IVF_PQ':
        if INDEX_MODE == 'CPU':
            params = {"nlist": NLIST, "m": PQ_M}
        else:
            params = {"nlist": NLIST, "m": PQ_M, "gpu_ids": GPU_IDS,
                      "multi_gpu_mode": MULTI_GPU_MODE, "gpu_shard_type": GPU_SHARD_TYPE,
                      "multi_gpu_result_merge_use_gpu": MULTI_GPU_RESULT_MERGE_USE_GPU,
                      "use_precomputed": USE_PRECOMPUTED, "use_float16": USE_FLOAT16}
        params_add_index_mode(params, INDEX_MODE)
        index_param = {"index_type": index_type, "metric_type": METRIC_TYPE, "params": params}
    
    elif index_type == 'IVF_PQR':
        if INDEX_MODE == 'CPU':
            params = {"nlist": NLIST, "m": PQ_M, "refine_m": REFINEPQ_M}
        else:
            params = {"nlist": NLIST, "m": PQ_M, "refine_m": REFINEPQ_M, "gpu_ids": GPU_IDS,
                      "multi_gpu_mode": MULTI_GPU_MODE, "gpu_shard_type": GPU_SHARD_TYPE,
                      "multi_gpu_result_merge_use_gpu": MULTI_GPU_RESULT_MERGE_USE_GPU, "kfactor": K_FACTOR,
                      "use_precomputed": USE_PRECOMPUTED, "use_float16": USE_FLOAT16}
        params_add_index_mode(params, INDEX_MODE)
        index_param = {"index_type": index_type, "metric_type": METRIC_TYPE, "params": params}
    
    elif index_type == 'ScaNN': # TODO
        params = {"nlist": NLIST}
        params_add_index_mode(params, INDEX_MODE)
        index_param = {"index_type": index_type, "metric_type": METRIC_TYPE, "params": params}
    
    elif index_type == 'NTQBF':
        params = {"dim_binary": DIM_BINARY, "rotate": ROTATE}
        params_add_index_mode(params, INDEX_MODE)
        index_param = {"index_type": index_type, "metric_type": METRIC_TYPE, "params": params}
    
    elif index_type == 'DISKANN':
        params = {}
        params_add_index_mode(params, INDEX_MODE)
        index_param = {"index_type": index_type, "metric_type": METRIC_TYPE}
    

    LOGGER.info(index_param)
    return index_param


def get_search_params(search_param, index_type):
    if index_type == 'FLAT':
        search_params = {"metric_type": METRIC_TYPE}
    elif index_type == 'RNSG':
        search_params = {"metric_type": METRIC_TYPE, "params": {'search_length': search_param}}
    elif index_type == 'HNSW':
        search_params = {"metric_type": METRIC_TYPE, "params": {'ef': search_param}}
    elif index_type == 'ANNOY':
        search_params = {"metric_type": METRIC_TYPE, "params": {"search_k": search_param}}
    elif index_type == 'NTQBF':
        search_params = {"metric_type": METRIC_TYPE,
                         "params": {"k_factor": search_param, "use_k_selection": USE_K_SELECTION,
                                    "use_k_selection_sort_2th": USE_K_SELECTION_SORT_2TH}}
    elif index_type == 'DISKANN':
        search_params = {"metric_type": METRIC_TYPE, "params": {"search_list": search_param}}
    else:
        search_params = {"metric_type": METRIC_TYPE, "params": {"nprobe": search_param}}

    print(search_params)
    return search_params


def create_index(client, collection_name, index_type):
    index_param = get_index_params(index_type)
    time1 = time.time()
    client.create_index(collection_name, index_param)
    LOGGER.info(f"create index total cost time: {time.time() - time1}")
