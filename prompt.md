Aim : Create a web application (named : LearnML)using Streamlit that displays the output of the model and predictions on the selected dataset.
   - Step 1 : Make an Interactive web-app interface for users using python , scikit learn and streamlit .
   - step 2 : In the web-app add a dropdown menu for users to select the dataset they want to use [add dataset from the internet like "titanic" , "iris" , "diamonds" , "wine"].
   - step 3 : In the web-app add a button for users to submit the dataset.
   - step 4 : In the web-app add a text box for users to input the dataset.
   - step 5 : If users select the dropdown menu , then display the dataset in the text box. and also provide some basic insights of the data like (df.info),(df.describe),(df.isnull().sum())
   - step 6 : after describing about the dataset add a button that and pop message below the button that ask the users like "Are u want to nullify the dataset" , and after clicking the button , remove the null values from the dataset and display the dataset in the text box. and their shape .
   - step - 7 :  add a button here too and ask the user to "clcik here to encode the null values of the dataset using certain encoders " and as user clicks on that button encode the dataset using certain encoders like (LabelEncoder , OneHotEncoder , StandardScaler , MinMaxScaler)
   - step - 8 : after encoding the dataset , display the dataset in the text box. and their shape and also add a button for users to scale the data .
     - step - 9 : after users click on the button , scale the dataset using certain scalers like (StandardScaler , MinMaxScaler) and display the dataset in the text box. and their shape .
     - step - 10 : after scaling the dataset , display the dataset in the text box. and their shape .
     - step - 11 : after completing the above said instructions congralulate the users for succesfully completing the dataset preprocessing.
     - step - 12 : after completing the dataset preprocessing , add a button for users to train the model by selecting the certain model and prameters manually .
     - step - 13 : And after training ask the user to "click here to predict the dataset using the trained model" and as user clicks on that button predict the dataset using the trained model and display the predictions in the text box. and their shape .
     - step - 14 : after predicitons show the users about their accuracy metrics like (accuracy , precision , recall , f1_score)
     - step - 15 : after showing the accuracy metrics , add a button for users to "click here to download the predictions" and as user clicks on that button download the predictions in the csv file.
   
### Fine tunning the model

and one more thing add a suggestion bar that tells the users that this is the best model and also ask them to select their respective paramters soo that users can learn easily from by selecting mutilple paramters and see the real changes in the acurracy metrics of the dataset and also give them the remark like for optimal model result tell them that good choice and for their poor performance of the model tell the user that try something else parameters . My main goal is to make an interactive ml-pipeline web-app so that a begginer and intermedidate get the feel of doing ml-pipeline in real life