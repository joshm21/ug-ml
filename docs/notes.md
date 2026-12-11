# Intro (3 mins)
- Welcome, thanks for being here!
- Today we will get some practical experience building, inspecting, and improving a real machine learning model.
- Who has experience not just using machine learning models, but actually creating your own and using it to predict answers to new data?
- By the end of today, I hope you feel more confident about how machine learning models work, how to evaluate them, and how to create your own.
- We will work on a concrete problem, but I've structured the workshop so much of what you learn can be generalized.
- But before we dive in, I would like to say a few thank yous (Sulkhanishvili, Elene and Mariam, Mtsariashvili, mentors, you)

# Today's Challenge (10 mins)
- How would you explain machine learning to a 10 year old?
- Who has heard of sequence labeling? How would you explain that simply?
- Our challenge today is to develop a sequence labeling model that can segment Georgian verbs into their parts. (Don't worry if you aren't an expert at Georgian).
- We have a database of about 40k conjugated Georgian verbs, segmented into 6 slots. We want to develop a model that can automatically segment new verbs we give it into their smaller parts ("morphemes").
- Let's look at an example, v-ts'er. In our databse, we have both the full form, and also a "morpheme" dictionary that specifies the different parts of the full form. Every letter in the form fits into one of 6 possible slots. If you join the slots together in order, you get the full form.
- So we could tag each letter with which SLOT it is in, but we can also specify where in the slot it is (Beginning, Inside, or Outside). This is a common technique in sequence labeling refered to as BIO tagging.
- So for each character, we want the model to predict both which SLOT it belongs to, and it's position within the slot. So we have 18 possible labels for each character (6 slots * 3 BIO tags).
- There are other ways to encode the input data, but this is the system we will use today.
- Show examples. Ask students to guess the tags.

- At a high level, we are transforming our dataset into examples the model can learn from. If the model can learn to label each character in a given verb correctly, then it can automatically generate this metadata for new verbs.
- Once we prepare the examples for the model to learn from (encoding), we use a BiLSTM (a type of neural network) to train a model and save the weights so we can use it for new examples in the future.
- Questions?

# Setup (5 mins)
- Ok, let's get setup so you can begin practicing this on your own.
- I wrote some detailed instructions for you to follow. I will share the link in a minute.
- I also created a starter python notebook. The notebook handles the boilerplate for you so you can focus on the higher level concepts. Our goal is to develop a working model and understand how it works internally and how to evaluate and improve the results.
- It is also good to understand the lower level concepts, but that is not the focus of this workshop. We don't have enough time, and with LLMs, I find that you rarely need to write the boilerplate yourself.
- If you would like, you may work in a small group. If you don't feel comfortable writing python code yourself, I recommend working together with someone else.
- Share instructions link. Show how to use TOC.
- Open the Starter Notebook and make your own copy. Show TOC and File Browser. Show running a cell and re-running on update.
- If at any point you get stuck, please ask for help. No question is too small! There is also a completed notebook linked in the instructions that you can reference.
- Ready to start?

# Phase 1 (20 mins)
- Ok, our goal for the first phase is to encode our input data so the model can learn from it, and run an initial training session to establish a baseline to compare against in the future.
- Using the instructions, complete the tasks in Phase 1. Again, please feel free to ask for help if you need.

# Phase 2 (20 mins)
- If you weren't able to get a working baseline, feel free to copy the encode_bio_sequence function from the completed notebook.
- Now that we have a working baseline, let's demystify how the model is working and learn different techniques for evaluating it's performance.
- When you run the training, different information is printed to the output area and saved in the experiments folder.
- The instructions walk you through each bit of output, explains what it shows, provides a brief example, and asks a question to check your understanding.
- Complete each step in Phase 2 using the instructions. Ask if you need help.

# Phase 3 (40 mins)
- Check for understanding:
  * What happens to the logits as training progresses? 
  * What's the difference between exact match and F1?
  * Why does F1 score sometimes drop in later epochs?
  * What does a confusion matrix show?
- Questions from Phase 2?
- Now that we know how to evaluate the models performance, let's iteratively improve the model.
- Using the instructions, complete each step in Phase 3. Note how each change affects the model results.
- (Steps 3.3, 3.6, and 3.7 are most significant)

# Phase 4 (10 mins)
- Check for understanding:
  * Why is it important we don't leak validation or test data?
  * What is the purpose of a CRF layer? Do we hardcode the rules?

- Questions from Phase 3?
- In the last phase, we will compare the different training runs to each other, and also see how we can use the saved model weights to predict results on new verbs.

# Summary (3 mins)
- Questions from Phase 4?
- Review what we learned
- Next steps if you are interested (this Github repo and Colab notebook will remain public).
- Thank you so much! I will be free to chat for a while if you would like.
