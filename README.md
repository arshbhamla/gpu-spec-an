To run, use `python -m streamlit run app.py` in terminal
The CUDA dependency in app.py is hardcoded for my laptop, needs to be changed before using on another device

I have a few dependencies written in requirements.txt, to get it use this command:
`pip install -r requirements.txt`

Generating the CUDA executable:
`nvcc -O3 spectrum_analyzer.cu -o bin\spectrum_analyzer.exe -lcufft`
Generates the executable file
OR
`nvcc -O3 -arch=sm_120 -cudart hybrid spectrum_analyzer.cu -o bin\spectrum_analyzer.exe -lcufft`
This one specifies the GPU architecture, I've had better results specifying it

`.\bin\spectrum_analyzer.exe`
Checks the result if it works

Using the python app:
`python -m venv .venv`
This makes a virtual python environment
OR
`.venv\Scripts\activate`

For me, my windows terminal has this disabled, but you can bypass this stage and run what's below:

`python -m streamlit run app.py`
Runs the python app locally

Opens using: 
http://localhost:8501

A page should pop up on your browser with this

