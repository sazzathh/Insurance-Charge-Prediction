import numpy as np
import pandas as pd
import pickle
import gradio as gr
#1.Load the model
with open("Insurance_gb_model.pkl","rb") as file:
	model=pickle.load(file)

#2.the logic function
def insurance_predictor(age,sex,bmi,children,smoker,region):
	inputs_df=pd.DataFrame([[age,sex,bmi,children,smoker,region]],
				columns=["age","sex","bmi","children","smoker",
			   "region"])
	prediction=model.predict(inputs_df)[0]

	return f"Predicted Insurance Charges: ${prediction:,.2f}"

#3.the app interface
inputs=[
	gr.Number(label="Age",value=25),
	gr.Radio(["Male","Female"],label="Sex"),
	gr.Slider(10,60,step=1,label="BMI"),
	gr.Dropdown([0,1,2,3,4,5],value=0,label="Number of Children"),
	gr.Radio(["Yes","No"],label="Smoker"),
	gr.Dropdown(["southeast","southwest","northeast","northwest"],label="Region")
]
app=gr.Interface(
	fn=insurance_predictor,
	inputs=inputs,
	outputs="text",
	title="Insurance Charges Predcitor"
)
app.launch(share=True)