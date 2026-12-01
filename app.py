#pip install gunicorn
# Flask is a Python framework used to develop web applications.While deploying a Machine Learning model, Flask helps to create a web application 
# where users can enter input values and get predictions.

from flask import Flask, render_template, request # from the class flask, import the                                                          # required libraries
import pickle
import string

app = Flask(__name__) # app is an object, _name_-->built-in python variable,tells Flask                            # the name of the current Python module, 
                      # helps to access the template folder

# Load the saved model and CountVectorizer
with open('spam_model.pkl', 'rb') as file:
    CV, NB = pickle.load(file)


# Text cleaning function
def remove_punct(text):
    text = "".join(
        [char for char in text if char not in string.punctuation]
    )
    return text.lower()


# Home page
@app.route('/') #defines the homepage URL.
def home():          # When a user visits the homepage, the home() function executes.
    return render_template('index.html') #load and display the html file from the template folder


 # Prediction page
 # app.route() defines a URL for a particular function, '/predict' is the URL that
 #handles the prediction request,methods=['POST'] specifies that 
 #this route accepts POST requests.
@app.route('/predict', methods=['POST'])    
def predict():                                   
    message = request.form.get('message', '')  # receives the msg from user & send to flask

    if not message.strip():     #removes space in the message &checks for empty or not?,if                                 #it is false display the index file "Pls enter msg"              
        return render_template(
            'index.html',
            prediction="Please enter a message."
        )

    # Clean the message
    message_clean = [remove_punct(message)]
    # Convert text into numerical features
    message_cv = CV.transform(message_clean)
    # Predict
    pred = NB.predict(message_cv)

    if pred[0] == 0:
        result = "Spam Message"
    else:
        result = "Ham Message"

    return render_template('index.html', prediction=result)

if __name__ == '__main__': #runs the Flask web application on a local server.
    app.run(debug=True)    # Displays detailed error messages when an error occurs. # run --> python app.py