import os
import random
import threading
import time

from config import QPS_NQ, QPS_TOPK, QPS_RES, CONCURRENT
from performance_test import get_search_params, get_nq_vec

REQ_PER_THREAD = 10


def save_qps_res(collection_name, search_param, qps_res, rps_res):
    if not os.path.exists(QPS_RES):
        os.mkdir(QPS_RES)
    file_name = os.path.join(QPS_RES, collection_name + '_' + str(search_param) + '_qps.csv')
    with open(file_name, 'w', encoding='utf-8') as f:
        f.write("nq,topk,concurrent,qps,rps" + '\n')
        line = str(QPS_NQ) + ',' + str(QPS_TOPK) + ',' + str(CONCURRENT) + ',' + str(qps_res) + ',' + str(rps_res)
        f.write(line + '\n')


def search_req(client, query_list, topk, search_params):
    for _ in range(REQ_PER_THREAD):
        client.search_vectors(query_list, topk, search_params)


def qps(client, collection_name, search_param):
    data = get_nq_vec(-1)
    rand = sorted(random.sample(range(0, len(data)), QPS_NQ))
    query_list = [data[i] for i in rand]
    index_type = client.get_index_params()
    if index_type:
        index_type = index_type[0]['index_type']
    else:
        index_type = 'FLAT'
    search_params = get_search_params(search_param, index_type)
    print("collection name:", collection_name, "nq:", len(query_list), "topk:", QPS_TOPK, "concurrent:", CONCURRENT,
          "search_params:", search_params)
    thread_list = []
    for i in range(CONCURRENT):
        t = threading.Thread(target=search_req, args=(client, query_list, QPS_TOPK, search_params))
        thread_list.append(t)
    time_start = time.time()
    for t in thread_list:
        t.start()
    for t in thread_list:
        t.join()
    time_cost = time.time() - time_start
    rt = time_cost / (CONCURRENT * REQ_PER_THREAD)
    qt = rt / QPS_NQ
    qps_res = (CONCURRENT * REQ_PER_THREAD * QPS_NQ) / time_cost
    rps_res = (CONCURRENT * REQ_PER_THREAD) / time_cost
    print("time cost = %f" % time_cost)
    print("time per request = %f" % rt)
    print("time per query = %f" % qt)
    print("QPS = %f" % qps_res)
    print("RPS = %f" % rps_res)
    save_qps_res(collection_name, search_param, qps_res, rps_res)
    return qps_res, rps_res
