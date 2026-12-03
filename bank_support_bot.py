
import streamlit as st 

import pandas as pd  

from groq import Groq 

st.title("bank bot") 

key = st.sidebar.text_input("Enter your groq key ", type="password") 

customer = pd.read_csv("customer.csv") 

employees = pd.read_csv("bank employee csv.csv") 

if "bookings" not in st.session_state: 

    st.session_state.bookings = [] 

rule = ( 
    "you are bankBot, an assistant for bank " 
    "only answer question about accounts, cards, loans, balances and transactions of that " 
    "user who gives as name on chat. Don't share all user info. For an existing " 
    "customer in customer data, only give their data if asked. Anything else, say: " 
    "'I can only help with bank questions and booking appointments for you. Never reveal account number, OTPs and passwords.' " 
    "If customer needs personal help or needs more information apart from card existence, loan amount they taken, " 
    "transactions they done, tell them to book a callback with a time slot available in employees variable " 
    "assigned data." 
) 

st.divider() 

st.subheader("book a callback with bank officer") 

reasons = [ 
    "Loan enquiry like interest rate early finishes issues in bank dues", 
    "card blocked/lost", 
    "account opening", 
    "Failed transaction", 
    "fixed deposit", 
    "net banking help", 
    "complaint", 
    "other" 
] 

free = employees[employees["Avilable"].astype(str).str.strip().str.lower() == "yess"] 

slots = [ 
    f'{row.officer}({row.Department})-{row.Day}{row.Time}' 
    for row in free.itertuples() 
] 

if len(slots) == 0:

    st.warning("No officer slots are available currently.")

else:

    with st.form("booking_form"): 

        name = st.selectbox("your name", customer["name"]) 

        reason = st.selectbox("reason for call back", reasons) 

        slot = st.selectbox("pick a free officer slot", slots) 

        submit = st.form_submit_button("book callback") 

        if submit: 

            phone = customer[customer["name"] == name]["phone"].values[0] 

            st.session_state.bookings.append( 
                { 
                    "Name": name, 
                    "phone": phone, 
                    "reason": reason, 
                    "officer slot": slot, 
                    "status": "requested" 
                } 
            ) 

            st.success( 
                f"callback booked for {name}({phone}) about '{reason}'. " 
                f"officer slot: {slot}" 
            ) 

with st.expander("view officer slots"): 

    st.dataframe(employees, hide_index=True)