import streamlit as st
import pandas as pd
import numpy as np
from scipy.interpolate import griddata
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

st.set_page_config(layout="wide", page_title="Gravity Analyzer")

st.title("Análisis de Anomalía de Bouguer")

uploaded = st.file_uploader("Cargar archivo", type=['txt','dat'])


def parse_file(text):
    lines=text.splitlines()
    header=[]
    data=[]
    in_data=False
    for ln in lines:
        if 'end_of_head' in ln:
            in_data=True
            continue
        if not in_data:
            header.append(ln)
        else:
            p=ln.split()
            if len(p)>=3:
                try:
                    data.append([float(p[0])-360,float(p[1]),float(p[2])])
                except:
                    pass
    df=pd.DataFrame(data,columns=['longitude','latitude','bouguer_mgal'])
    return header,df


def profile(df,azimuth_deg):
    cx=df.longitude.mean(); cy=df.latitude.mean()
    az=np.deg2rad(azimuth_deg)
    x=(df.longitude-cx)*111*np.cos(np.deg2rad(cy))
    y=(df.latitude-cy)*111
    d=x*np.sin(az)+y*np.cos(az)
    out=df.copy()
    out['distance_km']=d
    out=out.sort_values('distance_km')
    return out[['distance_km','bouguer_mgal']]

if uploaded:
    txt=uploaded.read().decode('utf-8',errors='ignore')
    header,df=parse_file(txt)

    st.subheader('Encabezado')
    st.text('
'.join(header[:40]))

    st.subheader('Datos procesados')
    st.dataframe(df)

    xi=np.linspace(df.longitude.min(),df.longitude.max(),150)
    yi=np.linspace(df.latitude.min(),df.latitude.max(),150)
    XI,YI=np.meshgrid(xi,yi)
    Z=griddata((df.longitude,df.latitude),df.bouguer_mgal,(XI,YI),method='cubic')

    st.subheader('Mapa Bouguer Interpolado')
    fig=px.imshow(Z,origin='lower',aspect='auto',color_continuous_scale='RdBu_r')
    st.plotly_chart(fig,use_container_width=True)

    stats=[]
    tabs=st.tabs(['Perfiles','Residual grado1','Residual grado2'])

    with tabs[0]:
        for az in range(0,360,10):
            p=profile(df,az)
            stats.append([az,p.bouguer_mgal.mean(),p.bouguer_mgal.std(),p.bouguer_mgal.min(),p.bouguer_mgal.max()])
        st.dataframe(pd.DataFrame(stats,columns=['azimuth','mean','std','min','max']))

    with tabs[1]:
        az=st.slider('Azimuth G1',0,350,0,10)
        p=profile(df,az)
        X=p[['distance_km']]
        y=p['bouguer_mgal']
        reg=LinearRegression().fit(X,y)
        regional=reg.predict(X)
        residual=y-regional
        fig=go.Figure()
        fig.add_scatter(x=p.distance_km,y=y,name='Observed')
        fig.add_scatter(x=p.distance_km,y=regional,name='Regional')
        fig.add_scatter(x=p.distance_km,y=residual,name='Residual')
        st.plotly_chart(fig,use_container_width=True)

    with tabs[2]:
        az=st.slider('Azimuth G2',0,350,0,10,key='g2')
        p=profile(df,az)
        X=p[['distance_km']].values
        poly=PolynomialFeatures(2)
        XP=poly.fit_transform(X)
        reg=LinearRegression().fit(XP,p['bouguer_mgal'])
        regional=reg.predict(XP)
        residual=p['bouguer_mgal']-regional
        fig=go.Figure()
        fig.add_scatter(x=p.distance_km,y=p.bouguer_mgal,name='Observed')
        fig.add_scatter(x=p.distance_km,y=regional,name='Regional')
        fig.add_scatter(x=p.distance_km,y=residual,name='Residual')
        st.plotly_chart(fig,use_container_width=True)
else:
    st.info('Cargue un archivo.')
