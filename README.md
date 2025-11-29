# GenAI
GenAI RAG Web Application

**Creating a VENV and run jupyter inside the venv**
1. python -m venv myenv or uv venv my_env 
2. myenv\Scripts\activate
3. pip install ipykernel or uv pip install ipykernel
4. Add the Virtual Environment as a Kernel:
   python -m ipykernel install --user --name=myenv --display-name "Python (myenv)"
   This will register your virtual environment as a Jupyter kernel, so you can select it in Jupyter Notebook/Lab.
5. Now this venv can be connected to vs code kernel
6. pip install -r requirements.txt

