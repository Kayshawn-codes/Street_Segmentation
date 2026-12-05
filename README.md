# How to run the application
In the top level directory run:
```
streamlit run app.py

```
Ensure that the packages are installed before attempting to run
# Required packages
Also listed in requirements.txt. Install using:  
```
pip install -r requirements.txt
```  
streamlit  
ultralytics  
opencv-python-headless  
pillow  
numpy  
# Main training code 
Located in the Model_Training directory  
Python notebook with different runable sections used in my training  
Requires the cityscapes dataset [found here](https://www.cityscapes-dataset.com/) in a google drive using the file structure ovservable in the notebook. Included functions: 
- Load and validate training data
- Check drive to see if training is beginning or resuming
- Perform validation on the model as well as let users select images to validate on
# Application code
In the project folder run: streamlit run app.py  
The browser should open to http://localhost:
