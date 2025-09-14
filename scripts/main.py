import getopt
import sys

from hybrid_search import hybrid_search
from load import insert_data, create_index
from tensordb_helpers import MilvusHelper
from performance_test import performance, percentile_test
from qps_test import qps
from recall_test import recall


def main():
    try:
        opts, _ = getopt.getopt(
            sys.argv[1:],
            "hc",
            ["help", "collection=", "dim=", "index_type=", "percentile=", "create", "insert", "create_index", "compact",
             "performance", "qps", "index_info", "describe", "list", "has", "rows", "describe_index", "drop", "drop_index",
             "version", "percentile_test", "release", "search_param=", "recall", "partition_name=", "create_partition",
             "load", "load_progress", "index_progress", "calculate","hybrid_search","search_expr="]
        )
    except getopt.GetoptError:
        print("Error parameters, See 'python main.py --help' for usage.")
        sys.exit(2)

    for opt_name, opt_value in opts:
        if opt_name in ("-h", "--help"):
            print(
                "For parameter descriptions, please refer to README.md")
            sys.exit(0)

        elif opt_name == "--collection":
            collection_name = opt_value
        
        elif opt_name == "--compact":
            client = MilvusHelper()
            client.set_collection(collection_name)
            client.compact(collection_name)
            sys.exit(0)

        elif opt_name == "--index_type":
            index_type = opt_value

        elif opt_name == "--search_param":
            search_param = int(opt_value)

        elif opt_name == "--search_expr":
            search_expr = opt_value

        elif opt_name == "--percentile":
            percentile = int(opt_value)

        # create collection
        elif opt_name in ("-c", "--create"):
            client = MilvusHelper()
            print(client.create_collection(collection_name))
            sys.exit(0)

        # insert data to milvus
        elif opt_name == "--insert":
            client = MilvusHelper()
            client.set_collection(collection_name)
            insert_data(client, collection_name)
            sys.exit(0)

        # build index
        elif opt_name == "--create_index":
            client = MilvusHelper()
            client.set_collection(collection_name)
            create_index(client, collection_name, index_type)
            sys.exit(0)

        # test search performance
        elif opt_name == "--performance":
            client = MilvusHelper()
            client.set_collection(collection_name)
            performance(client, collection_name, search_param)
            sys.exit(0)

        elif opt_name == "--percentile_test":
            client = MilvusHelper()
            client.set_collection(collection_name)
            percentile_test(client, collection_name, search_param, percentile)
            sys.exit(0)

        # save search result
        elif opt_name == "--recall":
            client = MilvusHelper()
            client.set_collection(collection_name)
            recall(client, collection_name, search_param)
            sys.exit(0)

        # save search result
        elif opt_name == "--hybrid_search":
            client = MilvusHelper()
            client.set_collection(collection_name)
            hybrid_search(client, collection_name, search_param,search_expr)
            sys.exit(0)

        elif opt_name == "--qps":
            client = MilvusHelper()
            client.set_collection(collection_name)
            qps(client, collection_name, search_param)
            sys.exit(0)

        elif opt_name == "--partition_name":
            partition_name = opt_value

        elif opt_name == "--create_partition":
            # milvus = connect_server()
            client = MilvusHelper()
            client.set_collection(collection_name)
            status = client.create_partition(partition_name)
            print(status)
            sys.exit(0)

        # present collection info
        elif opt_name == "--index_info":
            client = MilvusHelper()
            client.set_collection(collection_name)
            print(client.get_index_params())
            sys.exit(0)

        # Show if collection exists
        elif opt_name == "--has":
            client = MilvusHelper()
            client.set_collection(collection_name)
            print(client.has_collection(collection_name))
            sys.exit(0)

        # Get collection row count
        elif opt_name == "--rows":
            client = MilvusHelper()
            client.set_collection(collection_name)
            print(client.count(collection_name))
            sys.exit(0)

        # Drop collection
        elif opt_name == "--drop":
            client = MilvusHelper()
            client.set_collection(collection_name)
            status = client.delete_collection(collection_name)
            print(status)
            sys.exit(0)

        # Drop index
        elif opt_name == "--drop_index":
            client = MilvusHelper()
            client.set_collection(collection_name)
            client.delete_index()
            sys.exit(0)

        elif opt_name == "--load":
            client = MilvusHelper()
            client.set_collection(collection_name)
            client.load_data()
            sys.exit(0)

        elif opt_name == "--list":
            client = MilvusHelper()
            print(client.list_collection())
            sys.exit(0)

        elif opt_name == "--index_progress":
            client = MilvusHelper()
            client.set_collection(collection_name)
            print(client.get_index_progress(collection_name))
            sys.exit(0)

        elif opt_name == "--load_progress":
            client = MilvusHelper()
            client.set_collection(collection_name)
            print(client.get_loading_progress(collection_name))
            sys.exit(0)

        elif opt_name == "--release":
            client = MilvusHelper()
            client.set_collection(collection_name)
            client.release_data()
            sys.exit(0)

        elif opt_name == "--calculate": # TODO
            client = MilvusHelper()
            # print(client.calculate_distance(vectors_left, vectors_right))
            sys.exit(0)


if __name__ == '__main__':
    main()
