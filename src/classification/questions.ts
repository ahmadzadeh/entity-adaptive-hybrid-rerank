import type { ClassifierQuestions } from '@mastra/core/classifier';

export const queryClassificationQuestions = {
  company: {
    type: 'choice',
    instructions:
      'Classify the company references explicitly present in the text. Do not infer missing company names from context.',
    criteria: {
      named_entity:
        'At least one specific company or organization name, acronym or identifiable brand is explicitly mentioned, including short acronyms and compound names written together, such as TE, ZF, ZFLifetec, ZF Lifetec, TIFS, Vitesco, Bosch, Siemens or BMW.',
      generic_reference:
        'Companies or organizations are mentioned only generically, using terms such as company, supplier, manufacturer, customer or organization.',
      not_present: 'No company or organization is referenced.',
    },
  },
  certification: {
    type: 'choice',
    instructions:
      'Classify the certification references explicitly present in the text. Do not infer missing certification names from context.',
    criteria: {
      named_entity:
        'At least one specifically named certification, certification scheme or identifiable standard is explicitly mentioned, such as ISO 9001, IATF 16949, TISAX, FSC or AS9100.',
      generic_reference: 'Certification is mentioned only as a general concept, without naming a specific certification.',
      not_present: 'No certification or industry standard is referenced.',
    },
  },
  special_term: {
    type: 'choice',
    instructions:
      'Classify domain-specific technical terms explicitly present in the text. Exclude ordinary job titles, company names and certifications. Do not infer missing technical details.',
    criteria: {
      specific_term:
        'At least one specific technical term, industrial process, material grade, product code or business-specific identifier is explicitly mentioned, such as CNC machining, MIG welding, AlSi10Mg, PA66 or PPAP.',
      generic_reference:
        'Technical or industrial concepts are mentioned only generically, without identifying a specific technical concept.',
      not_present:
        'No domain-specific technical concept is referenced. Ordinary job titles and general business vocabulary do not qualify.',
    },
  },
  query_scope: {
    type: 'choice',
    instructions:
      'Decide whether the text consists only of names, or also describes what is wanted. Judge only the words present; do not infer intent.',
    criteria: {
      entity_only:
        'The text is only one or more names of companies, organizations, brands, certifications or other named entities, optionally with a legal form such as AG or GmbH, and nothing else, such as Schaeffler, ZF Lifetec, TE Connectivity, Bosch Rexroth or IATF 16949.',
      with_context:
        'Besides any names, the text also contains a role, job title, department, function, task, topic or other descriptive word, such as Kundenbetreuer Schaeffler, Qualität ZF, RFQ Ansprechpartner ZF Lifetec or Sales Manager Bosch.',
      no_entity: 'The text does not name any specific company, organization, certification or other named entity.',
    },
  },
} as const satisfies ClassifierQuestions;

export type QueryClassificationQuestions = typeof queryClassificationQuestions;
export type QuestionId = keyof QueryClassificationQuestions;
export const questionIds = Object.keys(queryClassificationQuestions) as QuestionId[];
