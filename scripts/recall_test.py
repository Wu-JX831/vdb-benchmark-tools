import os
import random
import time

import numpy as np
import h5py

from config import RECALL_RAND_QUERY, RECALL_NQ, RECALL_TOPK, RECALL_RES, RECALL_CALC_SCOPE, RECALL_RES_TOPK, GROUNDTRUTH_FILE, IS_IVECS, IS_HDF5, HDF5_GT
from load import get_nq_vec, get_search_params


def save_search_res(collection_name, rand, results, search_param, query):
    if not os.path.exists(RECALL_RES):
        os.mkdir(RECALL_RES)
    file_name = os.path.join(RECALL_RES, collection_name + '_' + str(search_param) + '_' + str(query) + '_recall.txt')
    with open(file_name, 'w', encoding='utf-8') as f:
        for i, result in enumerate(results):
            for res in result:
                line = str(rand[i]) + ' ' + str(res) 
                f.write(line + '\n')
            f.write('\n')


def compute_recall(collection_name, query, results, search_param, rand):
    ids = []
    for result in results:
        temp = []
        for res in result:
            temp.append(res.id)
        ids.append(temp)

    gt_ids = load_gt_ids()
    recall_res = []
    for top_k in RECALL_CALC_SCOPE:
        recalls, count_all = compare_correct(query, top_k, rand, gt_ids, ids)

        if not os.path.exists(RECALL_RES_TOPK):
            os.makedirs(RECALL_RES_TOPK)
        fname = collection_name + '_' + str(search_param) + '_' + str(query) + "_" + str(top_k) + ".csv"
        fname = os.path.join(RECALL_RES_TOPK, fname)
        with open(fname, 'w', encoding='utf-8') as f:
            f.write('query,topk,recall\n')
            for i in range(query):
                line = str(i + 1) + ',' + str(top_k) + ',' + str(recalls[i] * 100) + "%"
                f.write(line + '\n')
            f.write("max, average, min\n")
            f.write(str(max(recalls) * 100) + "%," + str(round(count_all / query / top_k, 3) * 100) + "%," + str(
                min(recalls) * 100) + "%\n")
        print("topk=", top_k, ", total accuracy", f'{(count_all / query / top_k) * 100:.3f}', "%")
        recall_res.append(round(count_all / query / top_k, 3))
    return recall_res


def load_gt_ids():
    gt_ids = []
    result = []
    if IS_IVECS is True:
        x = np.memmap(GROUNDTRUTH_FILE, dtype='uint8', mode='r')
        d = x[:4].view('int32')[0]
        gt_ids = x.view('int32').reshape(-1, d + 1)[:, 1:]
        gt_ids = gt_ids.tolist()
        return gt_ids
    if IS_HDF5 is True:
        f = h5py.File(GROUNDTRUTH_FILE, "r")
        gt_id = f[HDF5_GT]
        gt_id = gt_id[:].tolist()
        return gt_id
    
    with open(GROUNDTRUTH_FILE, 'r', encoding='utf-8') as f:
        for line in f.readlines():
            data = line.split()
            if data:
                result.append(int(data[0]))
            else:
                gt_ids.append(result)
                result = []
    return gt_ids


def compare_correct(query, top_k, rand, gt_ids, ids):
    recalls = []
    count_all = 0
    for i in range(query):
        milvus_results = []
        ground_truth = []
        for j in range(top_k):
            milvus_results.append(ids[i][j])
            ground_truth.append(gt_ids[int(rand[i])][j])
            # ground_truth += gt_ids[int(rand[i * top_k]) * config.ground_truth_topk + j]
        # print(milvus_results)
        # print(ground_truth)
        union = list(set(milvus_results).intersection(set(ground_truth)))
        recalls.append(len(union) / top_k)
        count_all += len(union)
    # print("topk_ground_truth:", topk_ground_truth)
    return recalls, count_all


def recall(client, collection_name, search_param):
    data = get_nq_vec(-1)
    if RECALL_RAND_QUERY:
        rand = sorted(random.sample(range(0, len(data)), RECALL_NQ))
    else:
        rand =range(0,RECALL_NQ)
    query_list = [data[i] for i in rand]
    index_type = client.get_index_params()
    if index_type:
        index_type = index_type[0]['index_type']
    else:
        index_type = 'FLAT'
    # index_type = index_type[0]['index_type']
    search_params = get_search_params(search_param, index_type)
    print("collection name:", collection_name, "nq:", len(query_list), "topk:", RECALL_TOPK,
          "search_params:", search_params)
    time_start = time.time()
    results = client.search_vectors(query_list, RECALL_TOPK, search_params)
    time_cost = time.time() - time_start
    print("time_search = ", time_cost)
    save_search_res(collection_name, rand, results, search_param, RECALL_NQ)

    recall_res = compute_recall(collection_name, RECALL_NQ, results, search_param, rand)
    return recall_res
