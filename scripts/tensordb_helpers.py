import sys
import time

from pymilvus import connections, FieldSchema, CollectionSchema, DataType, Collection, utility
from pymilvus.client.types import State
from pymilvus.exceptions import MilvusException

from config import TENSORDB_HOST, TENSORDB_PORT, TENSORDB_USER, TENSORDB_PASSWD, PRINT_VECTOR, VECTOR_DIMENSION, SHARDS_NUM
from logs import LOGGER


class MilvusHelper:
    """
    Say something about the ExampleCalass...

    Args:
        args_0 (`type`):
        ...
    """

    def __init__(self):
        try:
            self.collection = None
            connections.connect(host=TENSORDB_HOST, port=TENSORDB_PORT, user=TENSORDB_USER, password=TENSORDB_PASSWD)
            LOGGER.debug(f"Successfully connect to TENSORDB with IP:{TENSORDB_HOST} and PORT:{TENSORDB_PORT}")
        except MilvusException as e:
            LOGGER.error(f"Failed to connect TENSORDB: {e}")
            sys.exit(1)

    def set_collection(self, collection_name):
        try:
            if self.has_collection(collection_name):
                self.collection = Collection(name=collection_name)
            else:
                raise MilvusException(f"There is no collection named:{collection_name}")
        except MilvusException as e:
            LOGGER.error(f"ERROR: {e}")
            sys.exit(1)

    @staticmethod
    def has_collection(collection_name):
        # Return if TENSORDB has the collection
        try:
            return utility.has_collection(collection_name)
        except MilvusException as e:
            LOGGER.error(f"Failed to load data to TENSORDB: {e}")
            sys.exit(1)

    def create_collection(self, collection_name):
        # Create TENSORDB collection if not exists
        try:
            if not self.has_collection(collection_name):
                field1 = FieldSchema(name="id", dtype=DataType.INT64, descrition="int64", is_primary=True,
                                     auto_id=False)
                field2 = FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, descrition="float vector",
                                     dim=VECTOR_DIMENSION, is_primary=False)
                schema = CollectionSchema(fields=[field1, field2], description="collection description")
                self.collection = Collection(name=collection_name, schema=schema, shards_num=SHARDS_NUM)
                LOGGER.info(f"Create TENSORDB collection: <{collection_name}>, DIM: <{VECTOR_DIMENSION}>")
                return True

            self.collection = Collection(collection_name)
            LOGGER.debug(f"collection {collection_name} exists")
            return True
        except MilvusException as e:
            LOGGER.error(f"Failed to load data to TENSORDB: {e}")
            sys.exit(1)

    def insert(self, collection_name, vectors, ids=None):
        # Batch insert vectors to TENSORDB collection
        try:
            if not self.has_collection(collection_name):
                self.create_collection(collection_name)
            else:
                self.collection = Collection(collection_name)
            self.collection.insert([ids, vectors])
            LOGGER.debug(
                f"Insert vectors to TENSORDB in collection: {collection_name} with {len(vectors)} rows")
            return ids
        except MilvusException as e:
            LOGGER.error(f"Failed to load data to TENSORDB: {e}")
            sys.exit(1)

    def compact(self, collection_name):
        self.collection.flush()
        LOGGER.info(f"Flush segment to TENSORDB in collection: {collection_name} ")
        self.collection.compact()
        LOGGER.info(
            f"Compact segment to TENSORDB in collection: {collection_name} ")
        while True:
            status = self.collection.get_compaction_state()
            if status.state == State.Completed:
                LOGGER.info(f"compact state :{status}")
                break

            LOGGER.info(f"compact state :{status}")
            time.sleep(5)

    def create_index(self, collection_name, index_params):
        # Create IVF_FLAT index on TENSORDB collection
        try:
            status = self.collection.create_index(field_name="embedding", index_params=index_params)
            if not status.code:
                LOGGER.debug(
                    f"Successfully create index in collection:{collection_name} with param:{index_params}")
                return status
            raise MilvusException(status.message)
        except MilvusException as e:
            LOGGER.error(f"Failed to create index: {e}")
            sys.exit(1)

    @staticmethod
    def delete_collection(collection_name):
        # Delete TENSORDB collection
        try:
            utility.drop_collection(collection_name)
            LOGGER.debug("Successfully drop collection!")
            return "ok"
        except MilvusException as e:
            LOGGER.error(f"Failed to drop collection: <{e}>")
            sys.exit(1)

    def search_vectors(self, vectors, top_k, search_params, expr=None):
        # Search vector in TENSORDB collection
        try:
            output_fields=[]
            if PRINT_VECTOR:
                output_fields.append("embedding")
            res = self.collection.search(vectors, anns_field="embedding", param=search_params, limit=top_k, expr=expr, output_fields=output_fields)
            LOGGER.debug(f"Successfully search in collection: <{res}>")
            return res
        except MilvusException as e:
            LOGGER.error(f"Failed to search vectors in TENSORDB: <{e}>")
            sys.exit(1)

    def count(self, collection_name):
        # Get the number of TENSORDB collection
        try:
            num = self.collection.num_entities
            LOGGER.debug(f"Successfully get the num:{num} of the collection:{collection_name}")
            return num
        except MilvusException as e:
            LOGGER.error(f"Failed to count vectors in TENSORDB: {e}")
            sys.exit(1)

    def get_index_params(self):
        # get index info
        return [index.params for index in self.collection.indexes]

    def create_partition(self, partition_name):
        # create a partition for TENSORDB
        if self.collection.has_partition(partition_name):
            return f"This partition {partition_name} exists"

        partition = self.collection.create_partition(partition_name)
        return partition

    def delete_index(self):
        # drop index
        self.collection.drop_index()

    def load_data(self):
        # load data from disk to
        try:
            self.collection.load()
        except MilvusException as e:
            LOGGER.error(f"Failed load data: {e}")
            sys.exit(1)

    @staticmethod
    def list_collection():
        # List all collections.
        return utility.list_collections()

    @staticmethod
    def get_loading_progress(collection_name):
        # Query the progress of loading.
        return utility.loading_progress(collection_name)

    @staticmethod
    def get_index_progress(collection_name):
        # Query the progress of index building.
        return utility.index_building_progress(collection_name)

    def release_data(self):
        # release collection data from memory
        try:
            self.collection.release()
        except MilvusException as e:
            LOGGER.error(f"Failed release data: {e}")
            sys.exit(1)

    @staticmethod
    def calculate_distance(vectors_left, vectors_right):
        # Calculate distance between two vector arrays.
        return utility.calc_distance(vectors_left, vectors_right)

    def flush(self, collection_name):
        try:
            self.collection.flush()
            LOGGER.info(f"Flush segment to TENSORDB in collection: {collection_name}")
        except MilvusException as e:
            LOGGER.error(f"Failed to flush segment to TENSORDB: {e}")
            sys.exit(1)
