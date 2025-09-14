import os
import random
import time

from config import RECALL_NQ, RECALL_RES, RECALL_TOPK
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


def hybrid_search(client, collection_name, search_param, search_expr):
    data = get_nq_vec(-1)
    rand = sorted(random.sample(range(0, len(data)), RECALL_NQ))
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
    results = client.search_vectors(query_list, RECALL_TOPK, search_params, expr=search_expr)

    time_cost = time.time() - time_start
    save_search_res(collection_name, rand, results, search_param, RECALL_NQ)

    print("time_search = ", time_cost)
 