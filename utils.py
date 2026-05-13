import pandas as pd
import torch
import logging


def save_checkpoint(model, model_dir):
    torch.save(model.state_dict(), model_dir)


def resume_checkpoint(model, model_dir, device_id):
    state_dict = torch.load(model_dir,
                            map_location=lambda storage, loc: storage.cuda(device=device_id))  # ensure all storage are on gpu
    model.load_state_dict(state_dict)


def use_cuda(enabled, device_id=0):
    if enabled:
        assert torch.cuda.is_available(), 'CUDA is not available'
        torch.cuda.set_device(device_id)



def initLogging(logFilename):
    """Init for logging
    """
    logging.basicConfig(
                    level    = logging.DEBUG,
                    format='%(asctime)s-%(levelname)s-%(message)s',
                    datefmt  = '%y-%m-%d %H:%M',
                    filename = logFilename,
                    filemode = 'w');
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s-%(levelname)s-%(message)s')
    console.setFormatter(formatter)
    logging.getLogger('').addHandler(console)



def read_text(text_path):
    text_data = pd.read_csv(text_path, header=None, names=['item_id', 'CN_text', 'EN_text'])

    columns_as_lists = {col: text_data[col].tolist() for col in text_data.columns}
    print("item_id MAX == item_id length? ", max(columns_as_lists['item_id']) == len(columns_as_lists['item_id']) - 1)

    missing_value_found = False
    for i, x in enumerate(columns_as_lists['EN_text']):
        if x is None or x == '':
            print(f"item:{i}'s text miss value.")
            missing_value_found = True
    if not missing_value_found:
        print("text is complete.")
    return columns_as_lists['item_id'], columns_as_lists['CN_text'], columns_as_lists['EN_text']
