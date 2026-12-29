basic gpt learning
i am learning to make simple llm  , i will try my best lol

# setup

git clone https://github.com/samirgaire10/Basic_Gpt_learning.git
cd Basic_Gpt_learning 

run all 1 by 1 in terminal 
----------------------------------
create virtual python env...

py -3.12 -m venv llm-env

Activate virtual python env
.\llm-env\Scripts\activate.bat

update pip 
python.exe -m pip install --upgrade pip

install torch this is for my device .... cpu only ...
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cpu

go here and check for your device 
https://pytorch.org/get-started/locally/
------------------------



checkpoints in the folder trained data ...

dataset  put your data which u want to train ai/llm/program on .....

lessons  my learning data not needed lol .....

minigpt.py     after putting training data inside dataset folder run minigpt.py which will start training .....

.....
