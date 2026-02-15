from flask import Flask, render_template, request
import pickle

app = Flask(__name__)
model = pickle.load(open("churn_model.pkl", "rb"))

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = ""
    if request.method == "POST":
        tenure = int(request.form["tenure"])
        monthly = int(request.form["monthly"])
        support = int(request.form["support"])
        contract = request.form["contract"]
        
        contract_val = 1 if contract == "month" else 0
        
        result = model.predict([[tenure, monthly, support, contract_val]])
        
        if result[0] == 1:
            prediction = "Customer Will Churn"
        else:
            prediction = "Customer Will Stay"
            
    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
