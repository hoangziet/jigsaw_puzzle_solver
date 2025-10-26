from glob import glob 


ppa_files = glob("./debug/*.txt")

total_ppa = 0
for ppa_file in ppa_files:
    with open(ppa_file) as f:
        text = f.readline().strip()
    _ , ppa = text.split(':')
    ppa = float(ppa)
    total_ppa += ppa 
    
print(f"Average PPA: {total_ppa / len(ppa_files)}")