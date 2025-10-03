import json  
import os  

with open('dataset/fusion_images/metadata.json', 'r', encoding='utf-8') as f:  
    data = json.load(f)  
  
for emoji_code, emoji_data in data['data'].items():  
    for combo_code, combinations in emoji_data['combinations'].items():  
        for combo in combinations:  
            url = combo['gStaticUrl']  
            filename = url.split('/')[-1].replace('.png', '')  

            txt_filename = f"{filename}.txt"  
            description = f"{combo['alt'].replace('-', ' ')} emoji"  
              
            with open(f'dataset/fusion_images/{txt_filename}', 'w') as txt_file:  
                txt_file.write(description)