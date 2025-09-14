set -x
alias python3=python3.9
python3 main.py --collection ann_1m_sq8 --drop
python3 main.py --collection ann_1m_sq8 --create
python3 main.py --collection ann_1m_sq8 --insert

python3 main.py --collection=ann_1m_sq8 --rows

python3 main.py --collection ann_1m_sq8 --release

python3 main.py --collection ann_1m_sq8 --index_type IVF_PQ --create_index

python3 main.py --collection ann_1m_sq8 --index_type IVF_PQ --load

python main.py --collection=ann_1m_sq8 --search_param 128 --recall
