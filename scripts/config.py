TENSORDB_HOST = "127.0.0.1"
TENSORDB_PORT = 19530

TENSORDB_USER = ""  # "root" is the default TENSORDB username
TENSORDB_PASSWD = ""  # "TENSORDB" is the default TENSORDB password

# The number of log files will be saved
LOGS_NUM = 1

##################### Collection Parameters ########################################################
INDEX_MODE = "GPU" # CPU or GPU or ASCEND
GPU_IDS = "0,1"

METRIC_TYPE = 'L2'
VECTOR_DIMENSION = 128

# 分片数量
SHARDS_NUM = 1

MULTI_GPU_MODE = 2
GPU_SHARD_TYPE = 4
MULTI_GPU_RESULT_MERGE_USE_GPU = -1
USE_PRECOMPUTED = True
USE_FLOAT16 = True

##################### Indexing Parameters ##########################################################

# Index IVF parameters
NLIST = 4096
PQ_M = 8

K_FACTOR = 4
REFINEPQ_M = 8

# Index NSG parameters
SEARCH_LENGTH = 45
OUT_DEGREE = 50
CANDIDATE_POOL = 300
KNNG = 100

# Index HNSW parameters
HNSW_M = 16
EFCONSTRUCTION = 500

# Index ANNOY parameters
N_TREE = 8

# Index NTQBF parameters
DIM_BINARY = 20
ROTATE = 40

# 1 表示使用 0表示不使用
USE_K_SELECTION = 0

# 1 表示使用 0表示不使用
USE_K_SELECTION_SORT_2TH=0

##################### Insert Parameters ############################################################

# File type used for base and query
FILE_TYPE = [
    'npy',
    # 'csv',
    # 'fvecs',
    # 'bvecs',
    # 'hdf5'
]

# Point to directory of file data.
BASE_FILE_PATH = 'sift_data/milvus_sift1m'

# Does the data need to be normalized before insertion
IF_NORMALIZE = False

# If dealing with hdf5 files, specify base dataset.
HDF5_BASE = ''

# If dealing with bvecs or fvecs files. Import chunk size must be <= 256mb, 本参数仅对fvecs、bvecs和hdf5有效
TOTAL_VECTOR_COUNT = 1000000
IMPORT_CHUNK_SIZE = 100000

##################### Query dataset file Parameters ################################################

# Location of the query files, if it is stored as UINT8 csv or UINT8 npy
QUERY_FILE_PATH = 'sift_data/query_data/query.npy'
IS_UINT8 = False

# If dealing with hdf5 files, specify query dataset.
HDF5_QUERY = ''

##################### Ground Truth dataset file Parameters #########################################

# Location of ground truth file, and if it is a ivecs or hdf5
GROUNDTRUTH_FILE = 'sift_data/gnd/ground_truth_1M.txt'
IS_IVECS = False
IS_HDF5 = False

# If dealing with hdf5 files, specify query dataset.
HDF5_GT = ''

##################### Performance Test Parameters ##################################################

# Path to put performance results to, based on current directory.
PERFORMANCE_RESULTS_PATH = 'performance_result'

# Scope of performance results. For each NQ_Scope, all the TOPK values will be tested
NQ_SCOPE = [1, 10]
TOPK_SCOPE = [1, 10, 100, 500]

# The number of searches performed during the percentile test
PERCENTILE_NUM = 100

##################### Recall Test Parameters #######################################################

# Number of queries to be searched for in test
RECALL_NQ = 500

# TopK value to be computed for each query
RECALL_TOPK = 500

# Recall accuracies to be calculated, largest number must by < RECALL_TOPK
RECALL_CALC_SCOPE = [1, 10, 100, 500]

# Result locations
RECALL_RES = 'recall_result'
RECALL_RES_TOPK = 'recall_result/recall_compare_out'

##################### QPS Test Parameters #######################################################

# Number of queries to be searched for in test
QPS_NQ = 1

# TopK value to be computed for each query
QPS_TOPK = 1

# Concurrent number
CONCURRENT = 4

# Result locations
QPS_RES = 'qps_result'


# 打印向量到文件，仅限测试，会影响延迟
PRINT_VECTOR = False

# rand
RECALL_RAND_QUERY = True


##################### ASCEND Test Parameters #######################################################
ASCEND_DEVICE_ID = '0'
