# Scripts about Milvus

## Preparation
This project is the benchmark test based Milvus 2.2.x and 2.3.x.

Before running this project script, you need to start the service of milvus 2.2.x or 2.3.x.

Install python package:
```shell
pip install -r requirements.txt
```

## Scripts

| Parameter          | Description                                                  |
| ------------------ | ------------------------------------------------------------ |
| --collection       | Specify the name of the collection to be operated on         |
|                    |                                                              |
| --index_type       | When creating an index, you need to specify the index type<FLAT, IVF_FLAT, IVF_PQ, HNSW, ANNOY, DISKANN> |
| --search_param     | When querying, specify the parameter value when querying (When the index is of type Ivf, this parameter refers to Nprobe. When the index is HNSW, this parameter refers to EF. When the index is DISKANN, this parameter refers to search_list) |
| --create           | Perform the operation of creating a collection. This operation needs to specify two parameters: Collection and Dim |
| --insert           | Perform the operation of writing data. This operation needs to specify the parameter Collection |
| --create_index     | Perform indexing operations. This operation needs to specify the parameters Collection and Index |
| --performance      | Perform performance testing operations. This operation needs to specify the parameters Collection and Search_param |
| --percentile_test  | Testing the performance of Milvus p99  |
| --recall           | Perform recall test operations. This operation needs to specify the parameters Collection and Search_param |
| --partition_name   | Specify the partition label                                  |
| --create_partition | Perform the operation of creating a partition. This operation needs to specify the parameters Collection and Partition |
| --index_info       | View the index information of a certain collection. This operation needs to specify the parameter Collection |
| --index_progress   | View the index progress. This operation needs to specify the parameter Collection |
| --has              | Determine whether a collection exists. This operation needs to specify the parameter Collection |
| --rows             | View the number of vectors in a collection. This operation needs to specify the parameter Collection |
| --drop             | Delete the specified collection. This operation needs to specify the parameter Collection |
| --drop_index       | Delete the index of the specified collection. This operation needs to specify the parameter Collection |
| --load             | Load the specified collection data to memory |
| --list             | List all collections.|
| --release          | Release the specified collection data from memory|


## Configuration File

| Parameter   | Description                               | Defaults  |
| ----------- | ----------------------------------------- | --------- |
| TENSORDB_HOST | The IP where the TENSORDB server is located | 127.0.0.1 |
| TENSORDB_PORT | Port provided by TENSORDB server            | 19530     |
| TENSORDB_USER | Username used to access the TENSORDB server | root |
| TENSORDB_PASSWD | Password used to access the TENSORDB server | Milvus |
| LOGS_NUM | The number of log files will be saved            | 1     |

**Parameters required when creating a collection**：

| Parameter        | Description                                                  | Defaults |
| ---------------- | ------------------------------------------------------------ | -------- |
| ANN_FILED      | Specify the name of ann field of the collection | embedding       |
| METRIC_TYPE      | Specify the vector similarity calculation method when creating a collection | L2       |
| VECTOR_DIMENSION | Specify the vector dimension when creating a collection      | 128      |
| SHARDS_NUM      | Number of the shards for the collection to create | 1       |

**Parameters required for indexing**：

| Parameter      | Description                              | Defaults |
| -------------- | ---------------------------------------- | -------- |
| NLIST          | Nlist value when indexing                | 4096     |
| PQ_M           | M value when indexing PQ                 | 8       |
| HNSW_M         | M value for indexing HNSW                | 16       |
| EFCONSTRUCTION | Build the EFCONSTRUCTION value of HNSW   | 500      |
| N_TREE         | N_TREE value when indexing ANNOY         | 8        |

**Configuration parameters required when writing data**：

| Parameter          | Description                                                  | Defaults |
| ------------------ | ------------------------------------------------------------ | -------- |
| FILE_TYPE          | File format for writing data<npy,csv,bvecs,fvecs,hdf5>       | npy      |
| BASE_FILE_PATH     | The directory of data to be loaded in milvus                 | ''       |
| IF_NORMALIZE       | Does the data need to be normalized before insertion         | False    |
| HDF5_BASE          | If dealing with hdf5 files, specify base dataset             | ''       |
| TOTAL_VECTOR_COUNT | When the data format is bvecs or fvecs, the amount of data to be written | 1000000    |
| IMPORT_CHUNK_SIZE  | When the data format is bvecs or fvecs, the amount of data written into milvus each time(<=256MB) | 100000    |

**Configuration parameters required when performing search**：

| Parameter          | Description                                                  | Defaults |
| ------------------ | ------------------------------------------------------------ | -------- |
| QUERY_FILE_PATH          | The directory where the vector to be queried is located      | ''                  |
| IS_UINT8          | Whether the vector to be queried is stored as UINT8 csv or UINT8 npy | False                              |
| HDF5_QUERY       | If dealing with hdf5 files, specify query dataset         | ''    |

**Configuration parameters required when calculating recall rate**：

| Parameter          | Description                                                  | Defaults |
| ------------------ | ------------------------------------------------------------ | -------- |
| GROUNDTRUTH_FILE  | Standard result set for comparison with test results         | ''                                 |
| IS_IVECS       | If gt file is ivecs         | False    |
| IS_HDF5       | If gt file is hdf5         | False    |
| HDF5_GT       | If dealing with hdf5 files, specify query dataset         | ''    |

**Parameters required for performance test**

| Parameter                | Description                                                  | Defaults            |
| ------------------------ | ------------------------------------------------------------ | ------------------- |
| PERFORMANCE_RESULTS_PATH | Performance results will be saved in this folder             | 'performance_result '      |
| NQ_SCOPE                 | The nq value to be tested (Here means testing multiple nq values) | [1, 10, 100] |
| TOPK_SCOPE               | The topk value to be tested in each np (Here means testing multiple topk values) | [1, 10, 100, 500]  |
| PERCENTILE_TEST_NUM | The number of searches performed during the percentile test             | 100      |

**Parameters required for recall test**：

| Parameter         | Description                                                  | Defaults                           |
| ----------------- | ------------------------------------------------------------ | ---------------------------------- |
| RECALL_NQ         | The average recall results of the nq vectors to be calculated when testing recall | 100                                |
| RECALL_TOPK       | Topk value queried when testing recall                       | 100                                |
| RECALL_CALC_SCOPE | Multiple topk values to be calculated when calculating the recall rate, less than or equal to RECALL_TOPK | [1, 10, 100]                   |
| RECALL_RES  | The recall results are saved in this directory               | 'recall_result'                    |
| RECALL_RES_TOPK  | The average recall rate for each topk are saved in this directory | 'recall_result/recall_compare_out' |

**Parameters required for qps test**：

| Parameter         | Description                                                  | Defaults                           |
| ----------------- | ------------------------------------------------------------ | ---------------------------------- |
| QPS_NQ         | Number of queries to be searched for in one request | 1                                |
| QPS_TOPK       | Topk value queried when testing qps                       | 1                             |
| CONCURRENT | Number of threads performing search concurrently | 4                   |
| QPS_RES  | The qps results are saved in this directory               | 'qps_result'                    |

## Instructions

**1.Create a Collection**
```shell
python main.py --collection <collection_name> -c
```

**2. Create an index**
```shell
python main.py --collection <collection_name> --index_type <index_type> --create_index
```

**3. Data insert**
```shell
python main.py --collection <collection_name> --insert
```

**4. Load data to memory**
```shell
python main.py --collection <collection_name> --load
```

**5. Performance Test**
```shell
python main.py --collection <collection_name> --search_param <search_param> --performance
```

**6. Recall test**
```shell
python main.py --collection <collection_name> --search_param <search_param> --recall
```

**7. QPS test**
```shell
python main.py --collection <collection_name> --search_param <search_param> --qps
```

**8. p99 performance test**
```shell
python main.py --collection <collection_name> --search_param <search_param> --percentile 99 --percentile_test
```

**9.Create partition**
```shell
python main.py --collection <collection_name> --partition_name <partition_name> --create_partition
```

**10. View collection index information**
```shell
python main.py --collection <collection_name> --index_info
```

**11.Determine whether the collection exists**
```shell
python main.py --collection <collection_name> --has
```

**12.View the number of vectors in the collection**
```shell
python main.py --collection <collection_name> --rows
```

**13. List collection**
```shell
python main.py --list
```

**14. Release collection**
```shell
python main.py --collection <collection_name> --release
```

**15.Delete the index**
```shell
python main.py --collection <collection_name> --drop_index
```

**16.Delete the collection**
```shell
python main.py --collection <collection_name> --drop
```

**17. Collection's Index Progress**
```shell
python main.py --collection <collectoin_name> --index_progress 
```

**18. Collection's load Progress**
```shell
python main.py --collection <collectoin_name> --load_progress 
```
