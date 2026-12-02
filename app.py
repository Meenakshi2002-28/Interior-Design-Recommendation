import streamlit as st
import cv2
import numpy as np
from PIL import Image
import base64
from hybrid_recommend import recommend
import random
from datetime import datetime
from sklearn.cluster import KMeans


st.set_page_config(
    page_title="AI Interior Design Suite",
    layout="wide",
    page_icon="🏠",
    initial_sidebar_state="expanded"
)

# Custom CSS for better visual appeal
st.markdown("""
    <style>
    /* Main container styling */
    .main {
        padding: 0rem 1rem;
    }
    
    /* Title styling */
    .custom-title {
        text-align: center;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem;
        font-weight: bold;
        margin-bottom: 0rem;
    }
    
    /* Subtitle styling */
    .custom-subtitle {
        text-align: center;
        color: #666;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    
    /* Card styling for recommendations */
    .recommendation-card {
        background: white;
        padding: 1rem;
        border-radius: 15px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        transition: transform 0.3s ease;
        text-align: center;
    }
    
    .recommendation-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 6px 12px rgba(0,0,0,0.15);
    }
    
    /* Score badge styling */
    .score-badge {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 25px;
        font-weight: bold;
        text-align: center;
        margin-top: 0.5rem;
        display: inline-block;
    }
    
    /* Analysis card styling */
    .analysis-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 1rem;
        border-radius: 15px;
        margin: 0.5rem 0;
        border-left: 4px solid #667eea;
    }
    
    /* Tip card styling */
    .tip-card {
        background: #fff3cd;
        padding: 0.8rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        border-left: 4px solid #ffc107;
    }
    
    /* Style tag styling */
    .style-tag {
        background: #f0f0f0;
        color: #333;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.9rem;
        display: inline-block;
        margin: 0.2rem;
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background: linear-gradient(180deg, #f8f9fa 0%, #e9ecef 100%);
    }
    
    /* Upload box styling */
    .upload-box {
        border: 2px dashed #667eea;
        border-radius: 15px;
        padding: 2rem;
        text-align: center;
        background: #faf9ff;
    }
    
    /* Divider styling */
    .custom-divider {
        background: linear-gradient(90deg, transparent, #667eea, transparent);
        height: 2px;
        margin: 2rem 0;
    }
    
    /* Footer styling */
    .footer {
        text-align: center;
        padding: 2rem;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 10px;
        margin-top: 2rem;
    }
    
    /* Metric card styling */
    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    /* Color swatch styling */
    .color-swatch {
        width: 50px;
        height: 50px;
        border-radius: 10px;
        margin: 0 auto;
        border: 2px solid white;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    </style>
""", unsafe_allow_html=True)



def analyze_room_lighting(image):
    """Analyze room lighting conditions"""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    brightness = np.mean(gray)
    
    if brightness < 80:
        lighting = "🌙 Dark / Poorly Lit"
        advice = "Consider adding more light sources, using lighter colors, or adding mirrors to reflect light"
        icon = "💡"
    elif brightness < 150:
        lighting = "☀️ Moderate / Average Lighting"
        advice = "Good lighting condition. Consider accent lighting to highlight specific areas"
        icon = "👍"
    else:
        lighting = "✨ Bright / Well Lit"
        advice = "Excellent lighting! This space will look great with most design choices"
        icon = "🌟"
    
    return lighting, advice, icon, brightness

def detect_room_color_palette(image, k=3):
    pixels = image.reshape(-1, 3)
    
    kmeans = KMeans(n_clusters=min(k, len(pixels)), random_state=42, n_init=10)
    kmeans.fit(pixels)
    
    dominant_colors = kmeans.cluster_centers_.astype(int)
    percentages = np.bincount(kmeans.labels_) / len(pixels) * 100
    
    return dominant_colors, percentages

def get_style_recommendations(style):
    recommendations = {
        "modern": {
            "colors": ["White", "Gray", "Black", "Beige"],
            "furniture": ["Clean lines", "Minimalist pieces", "Functional designs"],
            "decor": ["Abstract art", "Geometric patterns", "Minimal accessories"],
            "materials": ["Glass", "Steel", "Concrete", "Wood"]
        },
        "industrial": {
            "colors": ["Gray", "Brown", "Black", "White"],
            "furniture": ["Metal frames", "Wooden surfaces", "Vintage pieces"],
            "decor": ["Exposed brick", "Pipe shelves", "Factory lighting"],
            "materials": ["Brick", "Metal", "Concrete", "Reclaimed wood"]
        },
        "bohemian": {
            "colors": ["Terracotta", "Teal", "Mustard", "Burgundy"],
            "furniture": ["Low seating", "Floor cushions", "Macrame"],
            "decor": ["Plants", "Tapestries", "Global textiles", "Patterns"],
            "materials": ["Natural fibers", "Wood", "Rattan", "Macrame"]
        },
        "traditional": {
            "colors": ["Cream", "Navy", "Burgundy", "Forest Green"],
            "furniture": ["Tufted sofas", "Wood cabinets", "Oriental rugs"],
            "decor": ["Crystal chandeliers", "Classic paintings", "Antique mirrors"],
            "materials": ["Mahogany", "Cherry wood", "Velvet", "Silk"]
        }
    }
    return recommendations.get(style.lower(), recommendations["modern"])





st.markdown('<h1 class="custom-title">🏠 AI Interior Design Suite</h1>', 
            unsafe_allow_html=True)
st.markdown('<p class="custom-subtitle">Upload a room image for AI-powered analysis, design recommendations, and smart insights</p>', 
            unsafe_allow_html=True)


with st.sidebar:
    st.markdown("### 🎨 Customize Your Experience")
    
    selected_style = st.selectbox(
        "Preferred Design Style",
        ["All", "boho", "industrial", "modern", "traditional"],
        help="Filter recommendations by specific design style"
    )
    
    st.markdown("---")
    
    st.markdown("### 🔧 Analysis Settings")
    
    show_scores = st.checkbox("Show similarity scores", value=True)
    enable_deep_analysis = st.checkbox("Enable deep room analysis", value=True)
    
    st.markdown("---")
    
    st.markdown("### 🎯 What Our AI Can Do")
    st.info(
        "**Complete Room Analysis:**\n\n"
        "• Style Recognition\n"
        "• Lighting Assessment\n"
        "• Color Palette Extraction\n"
        "• Design Recommendations\n"
        "• Improvement Tips\n\n"
        "Upload any room photo to get started!"
    )


tab1, tab2, tab3 = st.tabs([" Upload & Analyze", " Design Recommendations", " Design Guide"])

with tab1:
    uploaded_file = st.file_uploader(
        "Upload a photo of your room",
        type=['jpg', 'jpeg', 'png'],
        help="Supported formats: JPG, JPEG, PNG (Max 10MB)"
    )
    
    if uploaded_file is not None:
        col1, col2 = st.columns(2)
        
        image = Image.open(uploaded_file)
        img_array = np.array(image)
        
        with col1:
            st.markdown("### 📸 Uploaded Image")
            st.image(image, use_container_width=True)
        
        with st.spinner("🔍 Analyzing your room with AI..."):
            # Get design recommendations first
            with open("temp.jpg", "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            style_filter = None if selected_style == "All" else selected_style
            results, predicted_style, scores = recommend("temp.jpg", style=style_filter)
            
            if enable_deep_analysis:
                lighting, lighting_advice, lighting_icon, brightness = analyze_room_lighting(img_array)
                dominant_colors, color_percentages = detect_room_color_palette(img_array)
        
        with col2:
            st.markdown("### 💡 Lighting Analysis")
            
            st.markdown(f"""
            <div class='analysis-card'>
                <strong>{lighting_icon} Lighting Analysis</strong><br>
                {lighting}<br>
                <small style='color: #666;'>Brightness Level: {brightness:.0f}/255</small>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("### 🎨 Detected Style")
            st.markdown(f"""
            <div style='text-align: center; margin-top: 1rem;'>
                <div class='score-badge' style='background: linear-gradient(135deg, #667eea, #764ba2); font-size: 1.2rem;'>
                    🏠 {predicted_style.title()}
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            avg_score = np.mean(scores)
            st.markdown(f"""
            <div style='text-align: center; margin-top: 1rem;'>
                <small>AI Confidence: {avg_score:.1f}% </small>
                <progress value="{avg_score}" max="100" style="width: 100%; height: 10px; border-radius: 5px;"></progress>
            </div>
            """, unsafe_allow_html=True)
        
        # Color palette section
        if enable_deep_analysis:
            st.markdown("---")
            st.markdown("### 🎨 Detected Color Palette")
            
            color_cols = st.columns(min(5, len(dominant_colors)))
            for idx, (color, col) in enumerate(zip(dominant_colors[:5], color_cols)):
                hex_color = '#{:02x}{:02x}{:02x}'.format(color[0], color[1], color[2])
                with col:
                    st.markdown(f"""
                    <div style='text-align: center;'>
                        <div class='color-swatch' style='background-color: {hex_color};'></div>
                        <small>{color_percentages[idx]:.1f}%</small>
                    </div>
                    """, unsafe_allow_html=True)
            


with tab2:
    if uploaded_file is not None:
        st.markdown("### 🎨 AI-Powered Design Recommendations")
        st.markdown("*Based on your room's style, lighting, and color palette*")
        
        # Display recommendations with different sizes
        col_rec1, col_rec2 = st.columns(2)
        
        with col_rec1:
            st.markdown("#### 🌟 Top Match")
            img = cv2.imread(results[0])
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            st.image(img, use_container_width=True)
            if show_scores:
                st.markdown(f"""
                <div style='text-align: center;'>
                    <span class='score-badge'>⭐ {scores[0]:.1f}% Match</span>
                </div>
                """, unsafe_allow_html=True)
        
        with col_rec2:
            st.markdown("#### 🥈 Second Best")
            img = cv2.imread(results[1])
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            st.image(img, use_container_width=True)
            if show_scores:
                st.markdown(f"""
                <div style='text-align: center;'>
                    <span class='score-badge'>✨ {scores[1]:.1f}% Match</span>
                </div>
                """, unsafe_allow_html=True)
        
        # Remaining recommendations
        st.markdown("#### 💡 More Inspirations")
        col_rem1, col_rem2, col_rem3 = st.columns(3)
        for i, col in enumerate([col_rem1, col_rem2, col_rem3]):
            idx = i + 2
            if idx < len(results):
                img = cv2.imread(results[idx])
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                col.image(img, use_container_width=True)
                if show_scores:
                    col.caption(f"Match: {scores[idx]:.1f}%")
        
        # Design Tips Section (replaces Smart Insights)
       
        


with tab3:
    st.markdown("### 📚 Complete Design Guide")
    
    # Design style guide
    st.markdown("#### 🎨 Popular Design Styles Explained")
    
    style_guides = {
        "Modern": {
            "desc": "Clean, minimalist aesthetic with emphasis on function",
            "key_elements": ["Neutral colors", "Clean lines", "Minimal clutter", "Geometric shapes"],
            "best_for": ["Small spaces", "Urban apartments", "Office spaces"]
        },
        "Industrial": {
            "desc": "Raw, unfinished look celebrating architectural elements",
            "key_elements": ["Exposed brick", "Metal fixtures", "Reclaimed wood", "Utility lighting"],
            "best_for": ["Lofts", "Basement conversions", "Creative spaces"]
        },
        "Bohemian": {
            "desc": "Eclectic, free-spirited style with global influences",
            "key_elements": ["Patterns", "Plants", "Textiles", "Vintage pieces"],
            "best_for": ["Living rooms", "Bedrooms", "Creative studios"]
        },
        "Traditional": {
            "desc": "Classic, elegant style with timeless appeal",
            "key_elements": ["Symmetry", "Wood furniture", "Oriental rugs", "Crystal"],
            "best_for": ["Formal living rooms", "Dining rooms", "Master bedrooms"]
        }
    }
    
    for style, info in style_guides.items():
        with st.expander(f"**{style} Style**"):
            st.markdown(f"**Description:** {info['desc']}")
            st.markdown(f"**Key Elements:** {', '.join(info['key_elements'])}")
            st.markdown(f"**Best For:** {', '.join(info['best_for'])}")
    
    st.markdown("---")
    
    # Virtual consultation
    st.markdown("#### 🎯 Need Personalized Advice?")
    st.markdown("""
    Our AI can help you with:
    - **Color scheme recommendations** based on your room's lighting
    - **Furniture placement suggestions** for optimal flow
    - **Budget-friendly alternatives** to expensive designs
    - **Seasonal updates** to refresh your space
    
    👆 **Upload your room image to get started!**
    """)
    
    st.info("💡 **Pro Tip:** Use the 'Deep Room Analysis' feature in sidebar for more detailed insights!")


# ==========================================
# FOOTER
# ==========================================

st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)


