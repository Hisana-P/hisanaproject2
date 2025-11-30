import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,mean_absolute_percentage_error,r2_score

# LOAD DATA
dataset=pd.read_csv("C:/Users/HP/OneDrive/Desktop/project_2/Google_playstore/googleplaystore.csv")
df=pd.DataFrame(dataset)
print(df.head(10))
print(df.shape)
print(df.dtypes)

# DATA CLEANING

df=df.drop(columns=['Price','Genres','Current Ver','Android Ver'],axis=1)

print(df.isna().sum())

df=df[(df['Rating']>=0) & (df['Rating']<=5)]

df['Reviews']=pd.to_numeric(df['Reviews'],errors='coerce')

def convert_size(a):
    a = str(a)
    if "M" in a:
        return float(a.replace("M",""))
    elif "k" in a.lower():
        return float(a.lower().replace("k",""))/1024
    else:
        return np.nan

df['Size'] = df['Size'].apply(convert_size)
df['Size'] = df['Size'].fillna(df['Size'].median())

df['Installs']=df['Installs'].apply(lambda a :str(a).replace('+','').replace(',',''))
df['Installs']=pd.to_numeric(df['Installs'])
df=df.dropna(subset=['Installs'])

df['Last Updated']=pd.to_datetime(df['Last Updated'])
df['Updated_Year']=df['Last Updated'].dt.year
df=df.drop(['Last Updated'],axis=1)

# ONE-HOT ENCODING

x=df.drop(['Installs','App'],axis=1)
y=df['Installs']

x= pd.get_dummies(x, columns=['Category','Type','Content Rating'], drop_first=True)

#TRAIN TEST SPLIT & SCALING

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)

scaler=StandardScaler()
x_train=scaler.fit_transform(x_train)
x_test=scaler.transform(x_test)

# MODEL

obj=RandomForestRegressor(n_estimators=300, random_state=42)
model=obj.fit(x_train,y_train)
y_pred=model.predict(x_test)

print("MAE:",mean_absolute_error(y_test,y_pred))
print("MSE:", mean_squared_error(y_test,y_pred)) 
print("RMSE",np.sqrt(mean_squared_error(y_test,y_pred)))
print("R²:", r2_score(y_test,y_pred)) 
print("MAPE:", mean_absolute_percentage_error(y_test,y_pred))


from matplotlib import pyplot
import streamlit as st
import seaborn as sb
st.sidebar.title("Navigation")

option= st.sidebar.radio("Choose Option",["Prediction", "Visualisation","Recommended Apps by Rating","Recommended Apps by Category"])

# PREDICTION
if option == "Prediction":
    def input_feature():
        st.header("Install Prediction")
        col1, col2 = st.columns(2)

        with col1:
            Category= st.selectbox("Category",sorted(df['Category'].unique()))
            app_type = st.selectbox("Type",["Free", "Paid"])
            content_rating = st.selectbox("Content Rating",["Everyone","Teen","Mature 17+","Everyone 10+","Adults only 18+"])
        with col2:
            rating = st.slider("Rating", 1.0 , 5.0 , 4.3)
            reviews = st.slider("Reviews",1, 78158306 ,5930)
            size = st.slider("Size (MB)", 0.0 , 100.0, 14.0)
            Updated_Year= st.slider("Updated Year",2010 , 2018 , 2015)

        input_df=pd.DataFrame({"Category":[Category],
                    "Type":[app_type],
                    "Content Rating":[content_rating],
                    "Rating":[rating],
                    "Reviews":[reviews],
                    "Size":[size],
                    "Updated_Year":[Updated_Year]})

        input_df = pd.get_dummies(input_df,columns=['Category','Type','Content Rating'],drop_first=True)
        train_cols = x.columns
        input_df = input_df.reindex(columns=train_cols, fill_value=0)
        input_scaled = scaler.transform(input_df)
        if st.button("Predict Installs"):
            pred = model.predict(input_scaled)
            st.success(f"Predicted Installs : {int(pred[0]):,}")
    input_feature()

# DATA VISUALISATION
elif option == "Visualisation":
    st.header("Data Visualisation")

    # Histogram - installs
    st.subheader("1) Histogram Installs")
    fig1, ax1 = pyplot.subplots()
    pyplot.hist(df['Installs'], bins=30)
    pyplot.xlabel("Installs")
    pyplot.ylabel("Count")
    pyplot.title("Histogram of App Installs")
    st.pyplot(fig1)


    # 2) Scatter Plot – Rating vs Reviews
    st.subheader("2) Scatter Plot Rating vs Reviews")
    fig2, ax2 = pyplot.subplots()
    pyplot.scatter(df['Rating'], df['Reviews'], color="green",alpha=0.4, s=10)
    pyplot.xlabel("Rating")
    pyplot.ylabel("Reviews")
    pyplot.title("Rating vs Reviews")
    st.pyplot(fig2)


    # 3) Box Plot – Rating
    st.subheader("3) Box Plot Rating")
    fig3, ax3 = pyplot.subplots()
    sb.boxplot(y=df['Rating'], ax=ax3)
    pyplot.title("Box Plot of Ratings")
    st.pyplot(fig3)


    # 4) Bar Plot – Category Count
    st.subheader("4) Bar Plot Category Count")
    category_counts = df['Category'].value_counts().head(10)  # top 10
    fig4, ax4 = pyplot.subplots()
    category_counts.plot(kind='bar', ax=ax4)
    pyplot.ylabel("Count")
    pyplot.title("Top 10 Categories")
    st.pyplot(fig4)


    # 5) Pie Chart –Top 10 Categories
    st.subheader("5) Pie Chart-Category ")
    cata_counts = df['Category'].value_counts().head(10)
    fig5, ax5 = pyplot.subplots()
    pyplot.pie(cata_counts, labels=cata_counts.index, autopct='%1.1f%%')
    pyplot.title("Top 10 App Categories")
    st.pyplot(fig5)

# App recommendation

elif option == "Recommended Apps by Rating":
    st.header("Rating Based App Recommendation")
    user_rating = st.slider("Rating:", 1.0, 5.0, 4.0)

    recommended_apps = df[df['Rating'] >= user_rating]
    recommended_apps = recommended_apps[['App','Category','Rating','Installs','Reviews','Size']]
    recommended_apps = recommended_apps.sort_values(by=["Rating","Installs","Reviews"], ascending=[False,False,False])

    st.write(f"Top Apps with Rating >= {user_rating}")
    st.dataframe(recommended_apps.head(20))

elif option == "Recommended Apps by Category":
    st.header("Category Based App Recommendation")

    selected_category = st.selectbox("Choose Category", df['Category'].unique())

    filtered = df[df['Category'] == selected_category]
    filtered = filtered[['App','Category','Rating','Installs','Reviews','Size']]
    filtered = filtered.sort_values(by=["Rating","Installs","Reviews"], ascending=[False,False,False])

    st.write(f"Top Apps in Category: {selected_category}")
    st.dataframe(filtered.head(20))

