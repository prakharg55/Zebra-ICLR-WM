import json
import matplotlib.pyplot as plt


log_files=["train_sft.log"]


outfile=log_files[0][:-4]+"_plots"

metrics=['loss','eval_loss','eval_cell_accuracy','eval_puzzle_accuracy','eval_order_score']

plots=dict()
for metric in metrics:
    plot,ax=plt.subplots()
    plots[metric]={'plot':plot, 'ax':ax}

colors = plt.cm.get_cmap("tab10", 10)

c=0
for log_file in log_files:

    for metric in metrics:
        plots[metric]['list']=[]
        plots[metric]['epochs']=[]

    with open(log_file, encoding='utf-8', errors='ignore') as file:
        for line in file:
            line=line.strip()
            if 'epoch' not in line or '{' not in line: continue
            if line[0]!='{': line=line[line.index('{'):]
            line=line.replace("'",'"')
            if 'nan' in line: line=line.replace('nan', '0')
            try:
                d=json.loads(line)
            except:
                print(line)
                assert False
            print(d)

            for metric in metrics:
                if metric in d:
                    plots[metric]['list'].append(d[metric])
                    plots[metric]['epochs'].append(d['epoch'])

    for metric in metrics:
        plots[metric]['ax'].plot(plots[metric]['epochs'],plots[metric]['list'],label=log_file[:-4],color=colors(int(c)))

    c+=1

for metric in metrics:
    plots[metric]['ax'].set_xlabel('epoch')
    plots[metric]['ax'].set_ylabel(metric)
    plots[metric]['ax'].set_title(outfile)
    plots[metric]['ax'].legend()
    plots[metric]['plot'].savefig(f'{outfile}_{metric}.png')