from flask import Flask, render_template, request
import pandas as pd
import pickle

app = Flask(__name__)

# Load trained model
with open('house_model.pkl', 'rb') as file:
    saved_data = pickle.load(file)

model = saved_data['model']
columns = saved_data['columns']


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():

    area = float(request.form['area'])
    bedrooms = int(request.form['bedrooms'])
    bathrooms = int(request.form['bathrooms'])
    stories = int(request.form['stories'])
    parking = int(request.form['parking'])

    mainroad = request.form['mainroad']
    guestroom = request.form['guestroom']
    basement = request.form['basement']
    hotwater = request.form['hotwater']
    airconditioning = request.form['airconditioning']
    prefarea = request.form['prefarea']
    furnishing = request.form['furnishing']

    # Create input with the same columns as training
    input_data = pd.DataFrame(0, index=[0], columns=columns)

    # Add numerical values
    input_data['area'] = area
    input_data['bedrooms'] = bedrooms
    input_data['bathrooms'] = bathrooms
    input_data['stories'] = stories
    input_data['parking'] = parking

    # Add categorical values
    categories = {
        'mainroad_yes': mainroad,
        'guestroom_yes': guestroom,
        'basement_yes': basement,
        'hotwaterheating_yes': hotwater,
        'airconditioning_yes': airconditioning,
        'prefarea_yes': prefarea,
        'furnishingstatus_semi-furnished':
            furnishing == 'semi-furnished',
        'furnishingstatus_unfurnished':
            furnishing == 'unfurnished'
    }

    for column, value in categories.items():
        if column in input_data.columns:
            input_data[column] = int(value == 'yes' if isinstance(value, str) else value)

    # Predict price
    prediction = model.predict(input_data)[0]

    return render_template(
        'index.html',
        prediction=round(prediction, 2)
    )


if __name__ == '__main__':
    app.run(debug=True)