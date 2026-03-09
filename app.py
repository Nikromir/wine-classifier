import streamlit as st
import plotly.express as px
from model import Predictor

st.set_page_config(page_title="Классификатор вина", page_icon="🍷")
st.title("🍷 Классификатор сортов вина Пьемонта")
st.markdown("Введите химические параметры вина ниже, чтобы определить сорт:")

predictor = Predictor()

with st.form("wine_form"):
    col1, col2, col3 = st.columns(3)
    
    with col1:
        alcohol = st.number_input("Алкоголь (%)", value=13.0, step=0.01, 
                                  help="Содержание спирта в вине")
        malic_acid = st.number_input("Яблочная кислота", value=2.3, step=0.01, 
                                     help="Кислота, дающая свежую кислинку")
        ash = st.number_input("Зола", value=2.3, step=0.01, 
                              help="Общее содержание минералов")
        alcalinity = st.number_input("Щелочность золы", value=19.5, step=0.1)
        magnesium = st.number_input("Магний", value=100, step=1)
    
    with col2:
        phenols = st.number_input("Общие фенолы", value=2.3, step=0.01)
        flavanoids = st.number_input("Флавоноиды", value=2.0, step=0.01, 
                                     help="Самый важный параметр для вкуса и цвета")
        nonflavanoid = st.number_input("Нефлавоноидные фенолы", value=0.3, step=0.01)
        proantho = st.number_input("Проантоцианидины", value=1.6, step=0.01, 
                                   help="Таннины — отвечают за терпкость")
        color = st.number_input("Интенсивность цвета", value=5.0, step=0.1)
    
    with col3:
        hue = st.number_input("Оттенок", value=1.0, step=0.01, 
                              help="Оттенок цвета (показывает возраст вина)")
        od280 = st.number_input("OD280/OD315", value=3.0, step=0.01)
        proline = st.number_input("Пролин", value=1000, step=10, 
                                  help="Аминокислота, очень важна для сорта")

    submitted = st.form_submit_button("🔮 Определить сорт вина", type="primary")

if submitted:
    features = [alcohol, malic_acid, ash, alcalinity, magnesium,
                phenols, flavanoids, nonflavanoid, proantho, color,
                hue, od280, proline]
    
    result = predictor.predict(features)
    
    st.success(f"**Предсказанный сорт: {result['class_ru']} ({result['class_name']})**")
    st.write(f"Уверенность модели: **{result['confidence']:.1%}**")

    st.info(f"🍇 **О сорте:** {result['description']}")

    fig = px.bar(
        x=list(result['probabilities'].keys()),
        y=list(result['probabilities'].values()),
        title="Вероятности по сортам",
        labels={'x': 'Сорт вина', 'y': 'Вероятность'},
        text_auto='.1%',
        color=list(result['probabilities'].keys()),
        color_discrete_sequence=px.colors.qualitative.Set2
    )
    fig.update_layout(showlegend=False, yaxis_tickformat='.0%')
    st.plotly_chart(fig, use_container_width=True)