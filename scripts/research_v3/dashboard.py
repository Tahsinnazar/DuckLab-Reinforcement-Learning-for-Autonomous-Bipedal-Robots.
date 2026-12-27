"""Desktop launcher: native interactive camera + real TensorBoard training logs."""
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from pathlib import Path
import subprocess, webbrowser
ROOT=Path(__file__).resolve().parents[2]
root=tk.Tk(); root.title('Microduck V3 | Research console'); root.geometry('760x560')
root.configure(bg='#17212b')
style=ttk.Style(); style.theme_use('clam')
frame=ttk.Frame(root,padding=24); frame.pack(fill='both',expand=True)
ttk.Label(frame,text='MICRODUCK / V3',font=('TkDefaultFont',23,'bold')).pack(anchor='w')
ttk.Label(frame,text='The Lazy Duck Problem • Experimental locomotion console').pack(anchor='w',pady=(0,18))
stage=tk.StringVar(value='Motion'); count=tk.StringVar(value='4'); ck=tk.StringVar(); status=tk.StringVar(value='Ready — no simulation running')
for label,var,values in [('Task',stage,['Motion','Recovery','Rise','Balance','MotionControl','RecoveryControl','RiseControl','BalanceControl']),('Viewer environments',count,['1','4','8'])]:
    ttk.Label(frame,text=label).pack(anchor='w'); ttk.Combobox(frame,textvariable=var,values=values,state='readonly').pack(fill='x',pady=(0,8))
ttk.Label(frame,text='Checkpoint (optional for latest V3; required for upstream demo)').pack(anchor='w')
row=ttk.Frame(frame); row.pack(fill='x'); ttk.Entry(row,textvariable=ck).pack(side='left',fill='x',expand=True)
ttk.Button(row,text='Browse',command=lambda: ck.set(filedialog.askopenfilename(initialdir=ROOT,filetypes=[('PyTorch checkpoint','*.pt')]))).pack(side='right')
processes=[]
def launch(args):
    try:
        p=subprocess.Popen(args,cwd=ROOT); processes.append(p); status.set('Started: '+args[2] if len(args)>2 else 'Started')
    except OSError as e: messagebox.showerror('Launch failed',str(e))
def view(agent):
    task='Mjlab-V3-'+stage.get()+'-MicroDuck'
    args=['uv','run','play',task,'--agent',agent,'--num-envs',count.get(),'--device','cuda:0','--viewer','native']
    if agent=='trained':
        if ck.get(): args+=['--checkpoint-file',ck.get()]
        else: return launch(['bash','scripts/research_v3/view.sh',stage.get(),count.get()])
    launch(args)
def upstream():
    if not Path(ck.get()).is_file(): return messagebox.showerror('Checkpoint','Select a compatible official VelStand checkpoint first.')
    launch(['uv','run','play','Mjlab-VelStand-Flat-MicroDuck','--agent','trained','--checkpoint-file',ck.get(),'--num-envs',count.get(),'--device','cuda:0','--viewer','native'])
def stop():
    for p in processes:
        if p.poll() is None: p.terminate()
    status.set('Stop requested')
for label,fn in [('View trained V3',lambda:view('trained')),('Random action diagnostic',lambda:view('random')),('Official VelStand demo',upstream),('Train selected task (500 iterations)',lambda:launch(['bash','scripts/research_v3/train.sh',stage.get()])),('Open TensorBoard',lambda:(launch(['uv','run','tensorboard','--logdir','logs/rsl_rl','--port','6006']),root.after(2500,lambda:webbrowser.open('http://localhost:6006')))),('Stop launched processes',stop)]:
    ttk.Button(frame,text=label,command=fn).pack(fill='x',pady=3)
ttk.Label(frame,text='Camera: use native viewer mouse orbit, pan and scroll zoom.\nMetrics: TensorBoard Episode_Reward/v3_*; control runs omit these rewards.',wraplength=690).pack(anchor='w',pady=10)
ttk.Label(frame,textvariable=status,wraplength=690).pack(anchor='w')
root.mainloop()
