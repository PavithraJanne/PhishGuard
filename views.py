from django.shortcuts import render, redirect
from django.urls import reverse_lazy
from django.contrib.auth.views import LoginView, PasswordResetView, PasswordChangeView
from django.contrib import messages
from django.contrib.messages.views import SuccessMessageMixin
from django.views import View
from django.contrib.auth.decorators import login_required 
from django.contrib.auth import logout as auth_logout
import numpy as np
import joblib
from .forms import RegisterForm, LoginForm, UpdateUserForm, UpdateProfileForm
import base64
from io import BytesIO
import seaborn as sns

import matplotlib.pyplot as plt
from django.http import JsonResponse

import tensorflow 
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from .models import Prediction1


def home(request):
    return render(request, 'users/home.html')

@login_required(login_url='users-register')


def index(request):
    return render(request, 'app/index.html')

class RegisterView(View):
    form_class = RegisterForm
    initial = {'key': 'value'}
    template_name = 'users/register.html'

    def dispatch(self, request, *args, **kwargs):
        # will redirect to the home page if a user tries to access the register page while logged in
        if request.user.is_authenticated:
            return redirect(to='/')

        # else process dispatch as it otherwise normally would
        return super(RegisterView, self).dispatch(request, *args, **kwargs)

    def get(self, request, *args, **kwargs):
        form = self.form_class(initial=self.initial)
        return render(request, self.template_name, {'form': form})

    def post(self, request, *args, **kwargs):
        form = self.form_class(request.POST)

        if form.is_valid():
            form.save()

            username = form.cleaned_data.get('username')
            messages.success(request, f'Account created for {username}')

            return redirect(to='login')

        return render(request, self.template_name, {'form': form})


# Class based view that extends from the built in login view to add a remember me functionality

class CustomLoginView(LoginView):
    form_class = LoginForm

    def form_valid(self, form):
        remember_me = form.cleaned_data.get('remember_me')

        if not remember_me:
            # set session expiry to 0 seconds. So it will automatically close the session after the browser is closed.
            self.request.session.set_expiry(0)

            # Set session as modified to force data updates/cookie to be saved.
            self.request.session.modified = True

        # else browser session will be as long as the session cookie time "SESSION_COOKIE_AGE" defined in settings.py
        return super(CustomLoginView, self).form_valid(form)


class ResetPasswordView(SuccessMessageMixin, PasswordResetView):
    template_name = 'users/password_reset.html'
    email_template_name = 'users/password_reset_email.html'
    subject_template_name = 'users/password_reset_subject'
    
    success_message = "We've emailed you instructions to reset your password."
    
    success_url = reverse_lazy('password_reset_done') 

class ChangePasswordView(SuccessMessageMixin, PasswordChangeView):
    template_name = 'users/change_password.html'
    success_message = "Successfully Changed Your Password"
    success_url = reverse_lazy('users-home')

from .models import Profile

def profile(request):
    user = request.user
    # Ensure the user has a profile
    if not hasattr(user, 'profile'):
        Profile.objects.create(user=user)
    
    if request.method == 'POST':
        user_form = UpdateUserForm(request.POST, instance=request.user)
        profile_form = UpdateProfileForm(request.POST, request.FILES, instance=request.user.profile)

        if user_form.is_valid() and profile_form.is_valid():
            user_form.save()
            profile_form.save()
            messages.success(request, 'Your profile is updated successfully')
            return redirect(to='users-profile')
    else:
        user_form = UpdateUserForm(instance=request.user)
        profile_form = UpdateProfileForm(instance=request.user.profile)

    return render(request, 'users/profile.html', {'user_form': user_form, 'profile_form': profile_form})

import serial

try:
    ser = serial.Serial('COM3', 9600, timeout=1)
    use_iot = True
    print("IoT Connected")
except:
    use_iot = False
    print("IoT NOT Connected → Using manual input")
    


from django.shortcuts import render
from .models import Prediction
from transformers import BertTokenizer, BertForSequenceClassification
import torch
import serial



# ---------------- LOAD MODEL ----------------
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertForSequenceClassification.from_pretrained('App/saved_url_model')

model.eval()

def Deploy(request):
    if request.method == "POST":
        # 1️⃣ Get input from form
        result = None
        for key, value in request.POST.items():
            if key != 'csrfmiddlewaretoken':
                result = value
                break

        # 2️⃣ If form input is empty, fallback to IoT
        if (result is None or result.strip() == "") and use_iot:
            try:
                result = ser.readline().decode().strip()
                print("From IoT:", result)
            except:
                result = None

        # 3️⃣ If still empty, reload page
        if result is None or result.strip() == "":
            return render(request, 'app/Deploy.html', {"prediction_text": "No input provided"})

        print("Input received:", result)

        # 4️⃣ Tokenize and predict
        inputs = tokenizer(
            result,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=128
        )

        with torch.no_grad():
            outputs = model(**inputs)
        predicted_class_id = torch.argmax(outputs.logits, dim=1).item()

        label_map = {0: "benign", 1: "defacement", 2: "malware", 3: "phishing"}
        predicted_class = label_map.get(predicted_class_id, "unknown")

        # 5️⃣ IoT serial write only if connected
        if use_iot:
            ser.write(b'A' if predicted_class_id == 0 else
                      b'B' if predicted_class_id == 1 else
                      b'C' if predicted_class_id == 2 else
                      b'D')

        # 6️⃣ Save to DB
        Prediction.objects.create(input_text=result, output_label=predicted_class)

        # 7️⃣ Render output page
        return render(request, 'app/output.html', {"prediction_text": predicted_class})

    else:
        # GET request -> show input page
        return render(request, 'app/Deploy.html')
model1 = tensorflow.keras.models.load_model('App/email.h5',compile=False)
dataset1 = "App/EMAIL.csv"

from .models import Prediction

def Deploy1(request):
    if request.method == "POST":
        # ----------------- Get input from form -----------------
        result = None
        for key, value in request.POST.items():
            if key != 'csrfmiddlewaretoken':  # skip CSRF token
                result = value
                break

        # ----------------- IoT fallback (optional) -----------------
        if (result is None or result.strip() == "") and use_iot:
            try:
                result = ser.readline().decode().strip()
                print("From IoT:", result)
            except:
                result = None

        # ----------------- Check if input is empty -----------------
        if result is None or result.strip() == "":
            return render(request, 'app/Deploy1.html', {"prediction_text": "No input provided"})

        print("Input received:", result)

        # ----------------- Preprocess text -----------------
        preprocessed_text = result.lower()

        # ----------------- Load dataset -----------------
        df = pd.read_csv(dataset1)
        df['Body'] = df['Body'].apply(lambda x: x.lower() if pd.notna(x) else "")
        label_encoder = LabelEncoder()
        df['Label'] = label_encoder.fit_transform(df['Label'])
        num_classes = len(label_encoder.classes_)

        X = df['Body']
        y = df['Label']
        y = to_categorical(y, num_classes=num_classes)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # ----------------- Tokenize -----------------
        max_words = 10000  
        max_sequence_length = 100 
        tokenizer = Tokenizer(num_words=max_words)
        tokenizer.fit_on_texts(X_train)

        input_sequence = tokenizer.texts_to_sequences([preprocessed_text])
        input_padded = pad_sequences(input_sequence, maxlen=max_sequence_length)

        # ----------------- Prediction -----------------
        predicted_probabilities = model1.predict(input_padded)
        predicted_class = np.argmax(predicted_probabilities, axis=1)[0]

        if predicted_class == 0:
            output_label = "ham"
            if use_iot:  # only write if IoT connected
                ser.write(b'E')
        else:
            output_label = "spam"
            if use_iot:
                ser.write(b'F')

        print("Predicted Label:", output_label)

        # ----------------- Save to database -----------------
        Prediction.objects.create(input_text=preprocessed_text, output_label=output_label)

        # ----------------- Render output page -----------------
        return render(request, 'app/output1.html', {"prediction_text": output_label})

    # ----------------- GET request -----------------
    return render(request, 'app/Deploy1.html')
def database(request):
    recent_predictions = Prediction.objects.all() # Get the 10 most recent predictions
    return render(request, 'app/database.html', {"recent_predictions": recent_predictions})

def database1(request):
    recent_predictions = Prediction1.objects.all().order_by('-created_at')[:50]  # Get the 10 most recent predictions
    return render(request, 'app/database1.html', {"recent_predictions": recent_predictions})




def report(request):
    return render(request, 'app/report.html')

def report1(request):
    return render(request, 'app/report1.html')



def logout_view(request):  
    auth_logout(request)
    return redirect('/')


from .models import Profile

def profile_list(request):
   recent_predictions = Profile.objects.all()
 
   return render(request,'app/profile_list.html',{'profiles':   recent_predictions })
