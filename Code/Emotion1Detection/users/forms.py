from django import forms
from .models import UserRegistrationModel


class UserRegistrationForm(forms.ModelForm):
    name = forms.CharField(widget=forms.TextInput(attrs={'title': 'Enter your full name'}), required=True, max_length=100)
    loginid = forms.CharField(widget=forms.TextInput(attrs={'title': 'Enter your login ID'}), required=True, max_length=100)
    password = forms.CharField(widget=forms.PasswordInput(attrs={'title': 'Enter your password'}),
                               required=True, max_length=100)
    mobile = forms.CharField(widget=forms.TextInput(attrs={'title': 'Enter your mobile number'}), required=True,
                             max_length=100)
    email = forms.EmailField(widget=forms.TextInput(attrs={'title': 'Enter your email address'}),
                            required=True, max_length=100)
    locality = forms.CharField(widget=forms.TextInput(), required=True, max_length=100)
    address = forms.CharField(widget=forms.Textarea(attrs={'rows': 4, 'cols': 22}), required=True, max_length=250)
    city = forms.CharField(widget=forms.TextInput(
        attrs={'autocomplete': 'off', 'title': 'Enter your city'}), required=True,
                           max_length=100)
    state = forms.CharField(widget=forms.TextInput(
        attrs={'autocomplete': 'off', 'title': 'Enter your state'}), required=True,
                            max_length=100)
    status = forms.CharField(widget=forms.HiddenInput(), initial='waiting', max_length=100)

    class Meta():
        model = UserRegistrationModel
        fields = '__all__'
