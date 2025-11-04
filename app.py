import streamlit as st
import os
import pickle
import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration
from peft import PeftModel, PeftConfig
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="T5 Summarization - Demo", layout="wide")

@st.cache_resource
def load_tokenizer_and_model(model_dir: str = './final_model', pkl_path: str = 't5_finetuned_model.pkl', use_pickle=False, device=None):
	"""Load tokenizer and model. Prefer loading the HF-style saved adapter in model_dir. If use_pickle=True, try loading the pickle file."""
	# Determine device
	if device is None:
		device = 'cuda' if torch.cuda.is_available() else 'cpu'

	# Try loading from HF-style saved directory with PEFT adapters
	if not use_pickle:
		if os.path.isdir(model_dir):
			# Check if adapter_config.json exists (indicates PEFT adapter directory)
			adapter_config_path = os.path.join(model_dir, 'adapter_config.json')
			
			if os.path.exists(adapter_config_path):
				# This is a PEFT adapter directory - load base model first
				tokenizer = T5Tokenizer.from_pretrained('t5-small')
				base_model = T5ForConditionalGeneration.from_pretrained('t5-small')
				
				# Try to load and merge PEFT adapters
				try:
					# Load the PEFT config
					peft_config = PeftConfig.from_pretrained(model_dir)
					
					# Load model with adapters
					with warnings.catch_warnings():
						warnings.simplefilter("ignore")
						model = PeftModel.from_pretrained(
							base_model, 
							model_dir,
							is_trainable=False,
							config=peft_config
						)
					
					# Merge adapters into base model (creates standard T5 model)
					model = model.merge_and_unload()
					
				except Exception:
					# Silently fall back to base model if adapter loading fails
					model = base_model
			else:
				# Try loading as a full model directory
				try:
					tokenizer = T5Tokenizer.from_pretrained(model_dir)
					model = T5ForConditionalGeneration.from_pretrained(model_dir)
				except Exception as e:
					raise RuntimeError(f"Failed to load model from {model_dir}: {e}")
			
			model.to(device)
			model.eval()
			return tokenizer, model, device

	# Fallback: try loading a pickled model package
	if use_pickle and os.path.exists(pkl_path):
		with open(pkl_path, 'rb') as f:
			package = pickle.load(f)

		# Package expected keys: 'model', 'tokenizer'
		tokenizer = package.get('tokenizer', None)
		model = package.get('model', None)

		if tokenizer is None or model is None:
			raise RuntimeError('Pickle file does not contain tokenizer and model keys')

		model.to(device)
		model.eval()
		return tokenizer, model, device

	raise FileNotFoundError('No model found in the provided locations.')

def generate_summary(article_text: str, tokenizer, model, device='cpu', max_length=128, num_beams=4, length_penalty=2.0, no_repeat_ngram_size=2):
	if not article_text or len(article_text.strip()) == 0:
		return ''

	prefix = 'summarize: '
	input_text = prefix + article_text.strip()

	inputs = tokenizer(input_text, return_tensors='pt', max_length=512, truncation=True, padding='longest')
	inputs = {k: v.to(device) for k, v in inputs.items()}

	with torch.no_grad():
		outputs = model.generate(
			**inputs,
			max_length=max_length,
			num_beams=num_beams,
			length_penalty=length_penalty,
			early_stopping=True,
			no_repeat_ngram_size=no_repeat_ngram_size,
		)

	summary = tokenizer.decode(outputs[0], skip_special_tokens=True, clean_up_tokenization_spaces=True)
	return summary

def main():
	st.title('T5 Summarization — Streamlit Demo')

	st.sidebar.header('Model & Inference Settings')
	model_source = st.sidebar.selectbox('Model source', options=['./final_model (recommended)', 't5_finetuned_model.pkl (pickle)'])
	use_pickle = model_source.endswith('.pkl')

	device_choice = st.sidebar.selectbox('Device', options=['auto', 'cpu', 'cuda'])
	if device_choice == 'auto':
		device = 'cuda' if torch.cuda.is_available() else 'cpu'
	else:
		device = device_choice

	max_length = st.sidebar.slider('Max summary length', min_value=32, max_value=256, value=128, step=8)
	num_beams = st.sidebar.slider('Number of beams', min_value=1, max_value=8, value=4)
	length_penalty = st.sidebar.slider('Length penalty', min_value=0.5, max_value=3.0, value=2.0, step=0.1)
	no_repeat_ngram_size = st.sidebar.slider('No repeat n-gram size', min_value=0, max_value=4, value=2)

	st.sidebar.markdown('---')
	st.sidebar.markdown('Model files expected in the repository:\n- `final_model/` (HF + PEFT adapters)\n- `t5_finetuned_model.pkl` (pickle package)')

	# Load model
	try:
		with st.spinner('Loading tokenizer and model (cached)...'):
			tokenizer, model, device_loaded = load_tokenizer_and_model(model_dir='./final_model', pkl_path='t5_finetuned_model.pkl', use_pickle=use_pickle, device=(None if device=='auto' else device))
	except Exception as e:
		st.error(f'Failed to load model: {e}')
		st.stop()

	st.success(f'Model loaded on device: {device_loaded}')

	st.header('Enter article text')
	input_text = st.text_area('Article', height=300, placeholder='Paste the article text here...')

	col1, col2 = st.columns([1, 1])
	with col1:
		if st.button('Generate summary'):
			if not input_text or len(input_text.strip()) < 20:
				st.warning('Please provide a longer article (at least 20 characters).')
			else:
				with st.spinner('Generating summary...'):
					try:
						summary = generate_summary(input_text, tokenizer, model, device=device_loaded, max_length=max_length, num_beams=num_beams, length_penalty=length_penalty, no_repeat_ngram_size=no_repeat_ngram_size)
						st.subheader('Generated summary')
						st.write(summary)
					except Exception as e:
						st.error(f'Error during generation: {e}')
	with col2:
		st.subheader('Tips & Info')
		st.write('- For long articles, Streamlit may time out in low-memory environments. Consider shorter inputs or increasing max_length carefully.')
		st.write('- If the model produces very short/empty summaries, try increasing `num_beams` or `max_length` in the sidebar.')

	st.markdown('---')
	st.markdown('Run this app with:')
	st.code('streamlit run app.py', language='bash')


if __name__ == '__main__':
	main()
