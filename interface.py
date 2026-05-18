import wx
from PIL import Image
import torch
import random
from interface_utils import load_data_and_model, get_similarity

# Load data and model
val_pil_data, val_data_t, classes, concepts, device, model = load_data_and_model()

class ImageTextPanel(wx.Panel):
    def __init__(self, parent):
        super().__init__(parent)
        
        self.image_ctrl = wx.StaticBitmap(self, size=(400, 400))
        self.choice_important = wx.Choice(self, choices=["Option 1", "Option 2", "Option 3"])
        self.choice_superclass = wx.Choice(self, choices=["Option 1", "Option 2", "Option 3"])
        self.choice_around = wx.Choice(self, choices=["Option 1", "Option 2", "Option 3"])
        self.submit_button = wx.Button(self, label="Submit")
        
        self.submit_button.Bind(wx.EVT_BUTTON, self.on_submit)

        main_sizer = wx.BoxSizer(wx.HORIZONTAL)
        img_sizer = wx.BoxSizer(wx.VERTICAL)
        img_sizer.Add(self.image_ctrl, 0, wx.ALL | wx.CENTER, 10)
        main_sizer.Add(img_sizer, 0, wx.ALL | wx.CENTER, 10)
        
        right_sizer = wx.BoxSizer(wx.VERTICAL)
        right_sizer.AddSpacer(50)
        
        input_sizer = wx.BoxSizer(wx.VERTICAL)
        input_sizer.AddSpacer(20)
        input_sizer.Add(wx.StaticText(self, label="Imaging characteristics:"), 0, wx.ALL | wx.CENTER, 5)
        input_sizer.Add(self.choice_important, 0, wx.ALL | wx.CENTER, 5)
        input_sizer.Add(wx.StaticText(self, label="Associated findings:"), 0, wx.ALL | wx.CENTER, 5)
        input_sizer.Add(self.choice_superclass, 0, wx.ALL | wx.CENTER, 5)
        input_sizer.Add(wx.StaticText(self, label="Clinical impact considerations:"), 0, wx.ALL | wx.CENTER, 5)
        input_sizer.Add(self.choice_around, 0, wx.ALL | wx.CENTER, 5)
        input_sizer.Add(self.submit_button, 0, wx.ALL | wx.CENTER, 20)
        
        right_sizer.Add(input_sizer, 0, wx.ALL | wx.CENTER, 10)
        main_sizer.Add(right_sizer, 0, wx.ALL | wx.CENTER, 10)
        
        self.SetSizer(main_sizer)

        self.current_image_index = None
        self.current_concept_texts = []
        self.prediction_result = ""
        self.should_load_next_image = False
        self.buffer_image_and_prediction()

        print("Initialization complete")  # Debug information to confirm initialization

    def set_image(self, pil_image):
        try:
            print(f"Setting image")  # Debug information
            pil_image = pil_image.resize((400, 400), Image.LANCZOS)
            image_wx = wx.Image(pil_image.size[0], pil_image.size[1])
            image_wx.SetData(pil_image.convert("RGB").tobytes())
            self.image_ctrl.SetBitmap(wx.Bitmap(image_wx))
            self.Refresh()
            print("Image set")  # Debug information
        except Exception as e:
            print(f"Error setting image: {e}")

    def on_submit(self, event):
        print("on_submit called")  # Debug information to ensure method is called
        important_input = self.choice_important.GetStringSelection()
        superclass_input = self.choice_superclass.GetStringSelection()
        around_input = self.choice_around.GetStringSelection()

        if not important_input or not superclass_input or not around_input:
            wx.MessageBox('Please select an option in all fields.', 'Info', wx.OK | wx.ICON_INFORMATION)
            return
        
        # Check similarity with top concepts
        similarity_threshold = 0.70
        highest_similarity = 0
        similarity_results = []
        
        print(f"Comparing user input with concepts...")
        for concept_text in self.current_concept_texts:
            similarity = get_similarity(important_input, concept_text)
            similarity_results.append((concept_text, similarity, "Imaging characteristics"))
            print(f"Concept: {concept_text}, Similarity with 'Imaging characteristics': {similarity:.2f}")
            if similarity > highest_similarity:
                highest_similarity = similarity

            similarity = get_similarity(superclass_input, concept_text)
            similarity_results.append((concept_text, similarity, "Associated findings"))
            print(f"Concept: {concept_text}, Similarity with 'Associated findings': {similarity:.2f}")
            if similarity > highest_similarity:
                highest_similarity = similarity

            similarity = get_similarity(around_input, concept_text)
            similarity_results.append((concept_text, similarity, "Clinical impact considerations"))
            print(f"Concept: {concept_text}, Similarity with 'Clinical impact considerations': {similarity:.2f}")
            if similarity > highest_similarity:
                highest_similarity = similarity

        # Print similarity result
        print(f'User Inputs: {important_input}, {superclass_input}, {around_input}')
        print(f'Highest Similarity: {highest_similarity * 100:.2f}%')
        
        # Build result message
        result_message = f'Similarity: {highest_similarity * 100:.2f}%\n'
        if highest_similarity >= similarity_threshold:
            result_message += 'Loading next image...\n\n'
            print('Similarity above threshold. Loading next image...')
            self.should_load_next_image = True
        else:
            result_message += 'Similarity below threshold. Try again.\n\n'
            print('Similarity below threshold. Try again.')

        def filter_and_format(field, user_input):
            filtered_results = [f'Concept: {concept_text}, Similarity: {similarity:.2f}' 
                                for concept_text, similarity, _field in similarity_results 
                                if _field == field and similarity >= similarity_threshold]
            if filtered_results:
                return f'{field} - User Input: {user_input}\n' + '\n'.join(filtered_results) + '\n'
            return f'{field} - User Input: {user_input}\nNo concepts with similarity >= 70%\n'

        result_message += filter_and_format("Imaging characteristics", important_input)
        result_message += filter_and_format("Associated findings", superclass_input)
        result_message += filter_and_format("Clinical impact considerations", around_input)
        
        result_message += f'\nPredictions for the current image:\n{self.prediction_result}'

        wx.MessageBox(result_message, 'Info', wx.OK | wx.ICON_INFORMATION)
        
        # Use wx.CallAfter to update the GUI after the message box is closed
        wx.CallAfter(self.after_submit)


    def after_submit(self):
        self.choice_important.SetSelection(-1)
        self.choice_superclass.SetSelection(-1)
        self.choice_around.SetSelection(-1)

        if self.should_load_next_image:
            self.buffer_image_and_prediction()

    def buffer_image_and_prediction(self):
        print("buffer_image_and_prediction called")  # Debug information
        try:
            to_display = random.sample([i for i in range(len(val_pil_data))], k=1)
            self.current_image_index = to_display[0]
            with torch.no_grad():
                pil_image, label = val_pil_data[self.current_image_index]
                x = val_data_t[self.current_image_index][0]
                x = x.unsqueeze(0).to(device)
                
                print(f"Buffering image {self.current_image_index}")  # Debug information
                self.set_image(pil_image)
                
                outputs, concept_act = model(x)
                top_logit_vals, top_classes = torch.topk(outputs[0], dim=0, k=2)
                conf = torch.nn.functional.softmax(outputs[0], dim=0)
                self.prediction_result = f"Image:{self.current_image_index} Gt:{classes[int(label)]}, 1st Pred:{classes[top_classes[0]]}, {top_logit_vals[0]:.3f}, 2nd Pred:{classes[top_classes[1]]}, {top_logit_vals[1]:.3f}"
                
                # Select and buffer top contributing concepts
                contributions = concept_act[0] * model.final.weight[top_classes[0], :]
                top_contributions, top_indices = torch.topk(contributions, k=5)
                self.current_concept_texts = [concepts[idx] for idx in top_indices]
        except Exception as e:
            print(f"Error in buffer_image_and_prediction: {e}")

class ImageTextFrame(wx.Frame):
    def __init__(self):
        super().__init__(None, title='Image and Text Display')
        panel = ImageTextPanel(self)
        self.SetSize((800, 700))  # Increase window size
        self.Centre()
        self.Show()

def run_app():
    app = wx.App(False)
    frame = ImageTextFrame()
    app.MainLoop()
    print("Application started")  # Debug information
