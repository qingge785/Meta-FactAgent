# Set GPU device
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2" 
#os.environ["CUDA_VISIBLE_DEVICES"]="0,1,2,3"
#os.environ["CUDA_VISIBLE_DEVICES"]="2"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
# Standard library imports
import json
import logging
import shutil
import threading
import time
import traceback
from datetime import datetime

# Third-party imports
import pytz
import regex
import requests

# Local module imports

from VideoDescriptor import process_folder_videos_with_logging
from ClaimVerifer import *
from QuestionManager import *
from InformationRetriever import *
from Reasoner import *
from Config import PIPELINE_CONFIG, CLAIM_VERIFIER_CONFIG, DATASET_CONFIG


class BeijingFormatter(logging.Formatter):
    def converter(self, timestamp):
        dt = datetime.fromtimestamp(timestamp, tz=pytz.UTC)
        return dt.astimezone(pytz.timezone('Asia/Shanghai'))

    def formatTime(self, record, datefmt=None):
        dt = self.converter(record.created)
        return dt.strftime('%Y-%m-%d %H:%M:%S')

    def format(self, record):
        record.asctime = self.formatTime(record)
        return super().format(record)

logger = logging.getLogger()
logger.setLevel(logging.INFO)




def update_cv_result_with_ir_data(key, cv_output_file_path, ir_output_file_path):
    try:
        with open(ir_output_file_path, 'r') as ir_file:
            ir_data = json.load(ir_file)

        qa_data = ir_data.get('QA', {})

        cv_json_file_path = os.path.join(cv_output_file_path)

        with open(cv_json_file_path, 'r') as cv_file:
            cv_data = json.load(cv_file)

        if key in cv_data:
            if 'QA' in cv_data[key]:
                cv_data[key]['QA'].update(qa_data)
            else:
                cv_data[key]['QA'] = qa_data
        else:
            cv_data[key] = {'QA': qa_data}

        with open(cv_json_file_path, 'w') as cv_file:
            json.dump(cv_data, cv_file, indent=4)

        logging.info("Updated CV_result.json with QA data from IR_result.json")

    except Exception as e:
        logging.error(f"Failed to update CV_result.json: {e}")





def extract_qa_contexts(cv_output_file_path):
    if os.path.exists(cv_output_file_path):
        with open(cv_output_file_path, 'r', encoding='utf-8') as file:
            try:
                data = json.load(file)
            except json.JSONDecodeError:
                logging.error("Error reading JSON file.")
                return {}
    else:
        logging.error(f"File {cv_output_file_path} does not exist.")
        return {}

    new_QA_CONTEXTS = {}
    for key, value in data.items():
        if key == "Initial_Question_Generation":
            qa_subdict = value.get("QA", {})  # 先获取 QA 子字典
            #print(key)
            #print(qa_subdict.get("Question", ""))
            initial_question_generation = {
                "Question": qa_subdict.get("Question", ""),
                "Answer": qa_subdict.get("Answer", ""),
                "Confidence": qa_subdict.get("Confidence", "")
            }
            new_QA_CONTEXTS[key] = initial_question_generation
            #print(f"new_QA_CONTEXTS[key]:{new_QA_CONTEXTS[key]}")
        elif key.startswith("Follow_Up_Question_"):
            new_QA_CONTEXTS[key] = value

    return new_QA_CONTEXTS





def extract_video_id(CV_output_file_path):
    file_name = os.path.basename(CV_output_file_path)
    
    file_base_name = os.path.splitext(file_name)[0]
    
    video_id = file_base_name.replace("_CV_result", "")
    
    return video_id



def process_claim_verification(CV_output_file_path, Claim, Video_information, important_information ,  QA_CONTEXTS,event):
    #print(f"aa:{QA_CONTEXTS}")  
    if not os.path.exists(CV_output_file_path):
        with open(CV_output_file_path, 'w') as file:
            json.dump({}, file)

    with open(CV_output_file_path, 'r+') as file:
        data = json.load(file)
        data["Claim"] = Claim
        data["Video_information"] = Video_information
        file.seek(0)
        json.dump(data, file, indent=4)

    try:
        judgment, confidence = process_claim_verifier(Claim, Video_information, QA_CONTEXTS, CV_output_file_path)  #检索要改   判断信息是否足够判断 是否要加上important information
        logging.info("process_claim_verifier result - Judgment: %s, Confidence: %s", judgment, confidence)

        if_generate_question = not (judgment and confidence >= CLAIM_VERIFIER_CONFIG.get("confidence_threshold"))

        logging.warning("\n" * 5)
        logging.info("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
        logging.info("!!!!!!!!!! Processing Initial Question !!!!!!!!!!")
        logging.info("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
        logging.warning("\n" * 5)

        if if_generate_question:
            #max_attempts = CLAIM_VERIFIER_CONFIG.get("max_iterations")
            max_attempts = 1
            attempts = 0
            loop_count = 0
            is_now_QA_useful = False

            while not is_now_QA_useful and attempts < max_attempts:
                loop_count += 1
                if loop_count > 1:
                    if os.path.exists(IR_output_file_path):
                        os.remove(IR_output_file_path)
                    return  # 退出当前任务函数，主程序会自动处理下一个样例
                print(attempts)
                if event.is_set():  # 检查是否超时/终止
                    logging.info(f"任务{CV_output_file_path}已超时，终止处理")
                    return
                try:
                    key, primary_question, secondary_questions = generate_initial_question(Claim, Video_information, CV_output_file_path)

                    print(1)
                    logging.info("Generated Initial Question: %s", primary_question)

                    key_folder_path = os.path.join(os.path.dirname(CV_output_file_path), key)
                    os.makedirs(key_folder_path, exist_ok=True)
                    print(2)
                    IR_output_file_path = os.path.join(key_folder_path, "IR_result.json")

                    print(3)
                    video_id = extract_video_id(CV_output_file_path)
                    #print(f"bb:{QA_CONTEXTS}")  
                    information_retriever_complete(Claim, Video_information, QA_CONTEXTS, primary_question, IR_output_file_path, video_id)
                    logging.info("IR results saved to: %s", IR_output_file_path)
                    print(4)

                    with open(IR_output_file_path, 'r', encoding='utf-8') as file:
                        data = json.load(file)
                        newest_QA_Context = data['QA']
                    print(5)
                    is_now_QA_useful = get_validator_result(Claim, Video_information, newest_QA_Context)
                    print(6)
                    attempts += 1
                except Exception as e:
                    logging.error("Error in initial question generation attempt %d: %s", attempts, str(e))
                    logging.error(traceback.format_exc())
            # while if_generate_question:
            #     if event.is_set():
            #         logging.info(f"任务{CV_output_file_path}已超时，终止处理")
            #         return
            is_now_QA_useful = 1
            print(7)
            if is_now_QA_useful:
                update_cv_result_with_ir_data(key, CV_output_file_path, IR_output_file_path)
            else:
                logging.warning("Max generate_initial_question attempts reached and QA context is still not useful.")
        print(8)
        new_question_count = 1
        while if_generate_question:
            new_QA_CONTEXTS = extract_qa_contexts(CV_output_file_path)
            #print(f"cc:{new_QA_CONTEXTS}")  
            new_judgment, new_confidence = process_claim_verifier(Claim, Video_information, new_QA_CONTEXTS, CV_output_file_path)
            logging.info("New process_claim_verifier result - Judgment: %s, Confidence: %s", new_judgment, new_confidence)
            print(9)
            if new_judgment and new_confidence >= CLAIM_VERIFIER_CONFIG.get("confidence_threshold"):
                break

            #if new_question_count >= PIPELINE_CONFIG.get("max_cycles"):
            if new_question_count >= 1:
                break
            print(10)
            logging.warning("\n" * 5)
            logging.info("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
            logging.info("!!!!!!!!!! Processing question #%d !!!!!!!!!!", new_question_count)
            logging.info("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
            logging.warning("\n" * 5)

            new_question_count += 1

            max_attempts = CLAIM_VERIFIER_CONFIG.get("max_iterations")
            attempts = 1
            is_now_QA_useful = False

            while not is_now_QA_useful and attempts < max_attempts:
                try:
                    print(101)
                    new_key, follow_up_question = generate_follow_up_question(Claim, Video_information, new_QA_CONTEXTS, secondary_questions, CV_output_file_path)
                    logging.info("%s Generated Question: %s", new_key, follow_up_question)

                    new_key_folder_path = os.path.join(os.path.dirname(CV_output_file_path), new_key)
                    os.makedirs(new_key_folder_path, exist_ok=True)

                    IR_output_file_path = os.path.join(new_key_folder_path, "IR_result.json")

                    # information_retriever_complete(Claim, Video_information, new_QA_CONTEXTS, follow_up_question, IR_output_file_path)

                    video_id = extract_video_id(CV_output_file_path)

                    information_retriever_complete(Claim, Video_information, QA_CONTEXTS, follow_up_question, IR_output_file_path, video_id)

                    
                    logging.info("IR results saved to: %s", IR_output_file_path)

                    with open(IR_output_file_path, 'r', encoding='utf-8') as file:
                        data = json.load(file)
                        newest_QA_Context = data['QA']
                    
                    is_now_QA_useful = get_validator_result(Claim, Video_information, newest_QA_Context)
                    
                    attempts += 1
                except Exception as e:
                    logging.error("Error in follow-up question generation attempt %d: %s", attempts, str(e))
                    logging.error(traceback.format_exc())

            if is_now_QA_useful:
                update_cv_result_with_ir_data(new_key, CV_output_file_path, IR_output_file_path)
            else:
                logging.warning("Max generate_follow_up_question attempts reached and QA context is still not useful.")
        #print(f"path:{CV_output_file_path}")
        new_QA_CONTEXTS = extract_qa_contexts(CV_output_file_path)
        #print(f"dd:{new_QA_CONTEXTS}")
        final_json_answer = process_claim_final(Claim, Video_information,important_information, new_QA_CONTEXTS, CV_output_file_path)
        #final_json_answer = process_claim_final(Claim, Video_information, important_information , anomaly_information ,new_QA_CONTEXTS, CV_output_file_path)
        logging.info("final_json_answer \n%s", final_json_answer)

    except Exception as e:
        logging.error("An error occurred: %s", str(e))
        logging.error(traceback.format_exc())


def process_with_timeout(CV_output_file_path, Claim, Video_information,important_information , QA_CONTEXTS, timeout, event):
    thread = threading.Thread(target=process_claim_verification, args=(CV_output_file_path, Claim, Video_information, important_information  ,QA_CONTEXTS, event))
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        logging.error("Timeout reached for %s", CV_output_file_path)
        return 
        #event.set()
        #thread.join()  # 等待子线程清理并退出









def main():

    process_folder_videos_with_logging()

    root_dir = DATASET_CONFIG["root_dir"] #"/home/yinzihang/"
    target_folder = os.path.join(root_dir, DATASET_CONFIG["output_dir"]["test"])  #"/home/yinzihang/test_output"
    json_files = sorted([f for f in os.listdir(target_folder) if f.endswith('.json')], reverse=True)
    count = 0
    start_index=0   #433  #83
    json_files_process = json_files[start_index:]
    for file_name in json_files_process:
        try:
            count += 1
            print(f"---------- Processing {count}/{len(json_files_process)}: {file_name} ----------")
            json_file_path = os.path.join(target_folder, file_name) #"/home/yinzihang/test_output/2122600.json"
            file_base_name = os.path.splitext(file_name)[0] #2122600
            output_folder = os.path.join(target_folder, file_base_name)
            CV_output_file_path = os.path.join(output_folder, f"{file_base_name}_CV_result.json")

            if os.path.exists(CV_output_file_path):
                with open(CV_output_file_path, 'r', encoding='utf-8') as f:
                    cv_data = json.load(f)
                    if "Final_Judgement" in cv_data:
                        print(f"Skipping {file_name} as it has already been processed.")
                        continue

            if os.path.exists(output_folder):
                shutil.rmtree(output_folder)
            os.makedirs(output_folder, exist_ok=True)

            with open(json_file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            Claim = data["claim"]
            Video_information = data["Video_information"]

            log_file_name = f'{file_base_name}_claim_verifer.log'
            log_file_path = os.path.join(output_folder, log_file_name)

            if os.path.exists(log_file_path):
                os.remove(log_file_path)

            file_handler = logging.FileHandler(log_file_path)
            formatter = BeijingFormatter('%(asctime)s - %(threadName)s - %(levelname)s - %(message)s')
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

            timeout_event = threading.Event()
            timeout_minutes = 30
            #important_information
            #important_path = os.path.join("/home/yinzihang/test_video", file_base_name)
            important_path1 =os.path.join("/home/yinzihang/fact_check_results", f"{file_base_name}.json")
            with open(important_path1, 'r', encoding='utf-8-sig') as f:
                json_data = json.load(f)
            #important_information = json_data.get("Zero-Shot Detailed Inquiry Prompt", {}).get("important", "未找到important字段")
            #important_information = json_data.get("combined_description", "未找到combined_description字段")
            important_information = json_data.get("total_information", "未找到total_information字段")
            #print(important_information)
            # #anomaly_information
            # anomaly_path=os.path.join("/home/yinzihang/anomaly_result", f"{file_base_name}.json")
            # with open(anomaly_path, 'r', encoding='utf-8-sig') as f:
            #     json_data = json.load(f)
            # status = json_data.get("status")
            # if status == "0":
            #     anomaly_information = "The anomaly detection score is low, and the mismatch and aigc generation possibility are also low."
            # elif status == "1":
            # # 返回reason字段的值
            #     anomaly_information=json_data.get("reason", "未找到reason字段")
            
            process_with_timeout(CV_output_file_path, Claim, Video_information, important_information  , {}, timeout_minutes * 60, timeout_event)

            if timeout_event.is_set():
                print(f"Timeout reached for {file_name}. Skipping to the next file.")
                logger.removeHandler(file_handler)
                continue

            shutil.move(log_file_path, os.path.join(output_folder, log_file_name))
            logger.removeHandler(file_handler)
        except Exception as e:
            print(f"Error processing file {file_name}: {e}")
            logging.error(f"Error processing file {file_name}: {e}")
            logging.error(traceback.format_exc())
        finally:
            if 'file_handler' in locals():
                logger.removeHandler(file_handler)
if __name__ == "__main__":
    for attempt in range(1):
        try:
            main()
            break
        except Exception as e:
            print("Terminated")
            logging.error("Terminated")
            logging.error(traceback.format_exc())
            print("Error occurred during execution. Pausing for 10 seconds...")
            time.sleep(10)
        else:
            print("Processed successfully.")