import streamlit as st
from pathlib import Path

# Import Node so that when Streamlit runs this script as __main__,
# pickle can resolve __main__.Node inside the saved model.
from src.whotmodel import PostTrainedWhotAI, Node


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "objects" / "whotmodel"
TOKENS_PATH = PROJECT_ROOT / "objects" / "whottokens"


@st.cache_resource
def load_model() -> PostTrainedWhotAI:
    """Load the trained WHOT model and token dictionary once."""
    try:
        st.write(f"Loading model from: {MODEL_PATH}")
        st.write(f"Loading tokens from: {TOKENS_PATH}")
        return PostTrainedWhotAI(str(MODEL_PATH), str(TOKENS_PATH))
    except Exception as e:
        st.error(f"Failed to load model: {e}")
        st.write(f"Model path exists: {MODEL_PATH.exists()}")
        st.write(f"Tokens path exists: {TOKENS_PATH.exists()}")
        raise


SHAPES = ["circle", "triangle", "cross", "square", "star", "whot"]

NUMBERS_BY_SHAPE = {
    "circle":  [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14],
    "triangle": [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14],
    "cross":   [1, 2, 3, 5, 7, 10, 11, 13, 14],
    "square":  [1, 2, 3, 5, 7, 10, 11, 13, 14],
    "star":    [1, 2, 3, 4, 5, 7, 8],
    "whot":    [20],
}


def card_label(shape: str, number: int) -> str:
    """Return the canonical token string used by the model, e.g. 'circle 5'."""
    return f"{shape} {number}"


def select_card(key_prefix: str, label: str):
    col1, col2 = st.columns(2)
    with col1:
        shape = st.selectbox(
            f"{label} – shape",
            SHAPES,
            key=f"{key_prefix}_shape",
        )
    with col2:
        numbers = NUMBERS_BY_SHAPE[shape]
        number = st.selectbox(
            f"{label} – number",
            numbers,
            key=f"{key_prefix}_number",
        )
    return card_label(shape, number)


def main():
    st.title("WHOT AI – Next Move Assistant")
    st.write(
        "Select the **four cards in your hand** and the **card on the table**. "
        "The trained WHOT AI model will suggest the best card to play next."
    )

    try:
        model = load_model()
    except Exception as e:
        st.error("Could not load the model. Please check the deployment logs.")
        return

    st.subheader("Your hand (4 cards)")
    c1 = select_card("card1", "Card 1")
    c2 = select_card("card2", "Card 2")
    c3 = select_card("card3", "Card 3")
    c4 = select_card("card4", "Card 4")

    st.subheader("Card on the table")
    played = select_card("played", "Top card")

    if st.button("Get AI suggestion"):
        cards = [c1, c2, c3, c4]
        try:
            suggestion = model.predict(cards, played)
            st.success(f"Recommended move: **{suggestion}**")
        except KeyError as e:
            st.error(
                "The selected cards are not in the model's vocabulary. "
                "Please choose valid WHOT cards."
            )
            st.exception(e)
        except Exception as e:
            st.error("Something went wrong while querying the model.")
            st.exception(e)


if __name__ == "__main__":
    main()

