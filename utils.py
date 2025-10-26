import cv2
import pandas as pd
import numpy as np 
import os 

import configs


df = pd.read_csv("./puzzle_dataset/ground_truth.csv")






def display_image(image, ax):
    ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    ax.axis('off')
    
def extract_pieces(image):
    pieces = []
    for i in range(3):
        for j in range(5):
            piece = image[
                i*configs.CROP_HEIGHT:(i+1)*configs.CROP_HEIGHT, 
                j*configs.CROP_WIDTH:(j+1)*configs.CROP_WIDTH]
            pieces.append(piece)
    return pieces

def extract_edges(piece):
    edges = {
        "left": piece[:,0,:].reshape(120, 1, 3),
        "right": piece[:,-1,:].reshape(120, 1, 3),
        "top": piece[0,:,:].reshape(1, 120, 3),
        "bottom": piece[-1,:,:].reshape(1, 120, 3),
    }
    return edges 


def get_gt_indexes(filename):
    """
    Get GT indexes and top-left (if exists)

    Args:
        filename (_type_): _description_
        df (_type_): _description_

    Returns:
        _type_: _description_
    """
    row = df[df['image_filename'] == filename]
    return row.iloc[0, 2:].values.astype(int), row.iloc[0, 2].item()



def get_debug(pieces,grid,file_name):
    # re-arrange the image
    rearranged_image = np.zeros((configs.NROWS * 120, configs.NCOLS * 120, 3), dtype=np.uint8)
    for r in range(configs.NROWS):
        for c in range(configs.NCOLS):
            idx = grid[r * configs.NCOLS + c]
            piece = pieces[idx]
            rearranged_image[
                120 * r: 120 * (r + 1),
                120 * c: 120 * (c + 1),
                :
            ] = piece
    
    # save 
    os.makedirs("debug", exist_ok = True)
    debug_filepath = f"debug/{file_name}"
    cv2.imwrite(debug_filepath, rearranged_image)
    print(f"Debug image saved at: {debug_filepath}")

