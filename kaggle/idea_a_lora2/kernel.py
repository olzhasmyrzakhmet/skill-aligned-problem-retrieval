import glob, os, sys
d = os.path.dirname(glob.glob("/kaggle/input/**/job.json", recursive=True)[0])
sys.path.insert(0, d)
import idea_a_lora
idea_a_lora.main()
